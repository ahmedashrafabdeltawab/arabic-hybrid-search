# Arabic Hybrid Search

Search over Arabic text with BM25, dense embeddings, rank fusion and a reranker, measured stage by stage on 1,000 human-judged questions.

![Demo: BM25, dense retrieval and the full pipeline on the same question](media/demo-1.png)

[Watch the demo video](media/demo.mp4)

## Problem

Keyword search compares the surface form of words. Arabic writes the same word in many ways: القاهرة and القاهره, أحمد and احمد, كتاب and والكتاب. A question may also share no words with its answer. The right passage exists, but search does not return it, and a RAG system built on top answers without it.

The usual advice is to add hybrid search and a reranker. This project measures what each stage adds, and what it costs.

## Solution

```mermaid
flowchart LR
    Q[Question] --> A["BM25<br/>Arabic tokenizer"]
    Q --> B["Dense search<br/>bge-m3"]
    A -->|top 100| F["Reciprocal<br/>Rank Fusion"]
    B -->|top 100| F
    F -->|top 30| R["Cross-encoder<br/>bge-reranker-v2-m3"]
    R --> O[Final ranking]
```

- **Arabic tokenizer:** removes diacritics, unifies letter variants, then applies light10-style stemming ([`text.py`](hybrid_search/text.py)).
- **Dense search:** `bge-m3` through Ollama, with exact cosine search in NumPy.
- **Fusion:** RRF, plain and weighted. The weight is always chosen on different queries from the ones it is scored on.
- **Reranker:** a cross-encoder rescores the top 30 candidates.

## Results

50,000 passages and 1,000 questions from [MIRACL](https://huggingface.co/datasets/miracl/miracl) Arabic (dev split). Brackets show 95% bootstrap confidence intervals.

| System | nDCG@10 | MRR@10 | Recall@10 | Median latency |
|---|---|---|---|---|
| BM25, no Arabic processing (baseline) | 0.579 [0.557, 0.600] | 0.569 | 0.751 | 0.5 ms |
| BM25 + Arabic tokenizer | 0.639 [0.619, 0.658] | 0.612 | 0.848 | 0.4 ms |
| Dense (bge-m3) | 0.870 [0.856, 0.883] | 0.877 | 0.964 | 23 ms |
| Hybrid, plain RRF | 0.809 [0.793, 0.823] | 0.802 | 0.959 | 24 ms |
| Hybrid, weighted RRF | 0.872 [0.859, 0.885] | 0.878 | 0.969 | 24 ms |
| Dense + reranker | 0.898 [0.886, 0.910] | 0.901 | 0.976 | 501 ms |
| **Hybrid + reranker** | **0.900 [0.888, 0.911]** | **0.901** | **0.981** | 482 ms |

Paired differences in nDCG@10 on the same questions:

| Comparison | Difference | 95% CI |
|---|---|---|
| Arabic tokenizer vs. plain BM25 | +0.060 | [+0.043, +0.076] |
| Plain hybrid vs. dense | **-0.061** | [-0.075, -0.048] |
| Weighted hybrid vs. dense | +0.002 | [-0.002, +0.007] |
| Dense + reranker vs. dense | +0.028 | [+0.019, +0.037] |
| Hybrid + reranker vs. dense + reranker | +0.002 | [-0.000, +0.004] |

What this shows:

1. **Plain hybrid search was worse than dense search alone.** RRF gives both rankings the same vote, and BM25 was much weaker here. The weights chosen on held-out queries gave dense search 90 to 95% of the vote, which only brought the result back to the dense level.
2. **Arabic text processing is cheap and worth it for BM25.** Recall@10 rose from 0.751 to 0.848 with no model.
3. **The reranker helps, at about 20 times the latency.** With it, starting from hybrid or dense candidates made no clear difference.

On this data, dense search alone is the best trade-off when speed matters, and dense plus a reranker when quality does.

Measured on a laptop with an RTX 3050 Ti (4 GB). Raw numbers are in [`results/metrics.json`](results/metrics.json), and per-question scores in [`results/per_query.jsonl`](results/per_query.jsonl). The demo shows higher latencies than the table, which was measured under continuous load.

## Limitations

- **The corpus is reduced.** It holds every judged passage for the 1,000 questions plus random ones, instead of the full corpus of about 2 million. That makes search easier, so these scores are not comparable with the MIRACL leaderboard. Compare the systems with each other only.
- **bge-m3 may have an advantage.** Its [published training data](https://huggingface.co/datasets/Shitao/bge-m3-data) includes MIRACL.
- **Some labels are wrong.** For "which company produces the One Piece anime?", a video-game passage is labelled relevant, while the passage naming Toei Animation is labelled not relevant.
- **One domain.** Wikipedia in Modern Standard Arabic says nothing about dialects or other kinds of documents.

## Run it

You need Python 3.12 and [Ollama](https://ollama.com). An NVIDIA GPU is recommended for the reranker.

```bash
ollama pull bge-m3
pip install -r requirements.txt

python -m hybrid_search.cli prepare      # downloads about 320 MB, builds the 50,000-passage subset
python -m hybrid_search.cli evaluate     # reproduces the tables above
python -m hybrid_search.cli search "متى استقلت لبنان ؟"
streamlit run app.py
```

The first `evaluate` or `search` embeds the corpus (about 17 minutes on the laptop above) and caches it in `data/`. The reranker (2.3 GB) downloads on first use.

Tests need neither a GPU nor PyTorch:

```bash
pip install -r requirements-dev.txt
python -m pytest
```

## Project layout

```
hybrid_search/
  text.py         Arabic normalisation, stemming, tokenisation
  data.py         reproducible MIRACL subset
  retrievers.py   BM25, dense search, reranker
  fusion.py       Reciprocal Rank Fusion
  metrics.py      nDCG, MRR, recall, bootstrap intervals
  evaluate.py     full comparison, writes results/
  cli.py          prepare | evaluate | search
app.py            Streamlit demo
scripts/          demo video recorder
tests/
```

## Credits

Data: MIRACL (Zhang et al., 2023), Apache-2.0. Models: [bge-m3](https://huggingface.co/BAAI/bge-m3) and [bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) by BAAI. Methods: light10 stemming (Larkey et al., 2007) and Reciprocal Rank Fusion (Cormack et al., 2009). Code: MIT.
