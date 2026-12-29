"""Build a reproducible, laptop-sized subset of MIRACL Arabic (dev split)."""

import csv
import gzip
import json
import random
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import hf_hub_download

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
N_SHARDS = 5


@dataclass
class Dataset:
    doc_ids: list[str]
    texts: list[str]  # "title. passage"
    query_ids: list[str]
    queries: list[str]
    qrels: dict[str, set[str]]  # query id -> relevant doc ids


def reservoir_sample(items, k: int, rng: random.Random) -> list:
    """Uniform sample of k items from a stream of unknown length."""
    sample = []
    for i, item in enumerate(items):
        if i < k:
            sample.append(item)
        elif (j := rng.randint(0, i)) < k:
            sample[j] = item
    return sample


def parse_qrels(lines) -> dict[str, dict[str, int]]:
    judgements: dict[str, dict[str, int]] = {}
    for line in lines:
        query_id, _, doc_id, label = line.split()
        judgements.setdefault(query_id, {})[doc_id] = int(label)
    return judgements


def _corpus_stream():
    for shard in range(N_SHARDS):
        path = hf_hub_download(
            "miracl/miracl-corpus",
            f"miracl-corpus-v1.0-ar/docs-{shard}.jsonl.gz",
            repo_type="dataset",
        )
        with gzip.open(path, "rt", encoding="utf-8") as file:
            for line in file:
                yield json.loads(line)


def build(n_queries: int = 1000, n_docs: int = 50_000, seed: int = 42) -> None:
    """Keep every judged passage of the sampled queries, then add random passages."""
    rng = random.Random(seed)
    base = "miracl-v1.0-ar"
    topics = hf_hub_download(
        "miracl/miracl", f"{base}/topics/topics.{base}-dev.tsv", repo_type="dataset"
    )
    qrels = hf_hub_download(
        "miracl/miracl", f"{base}/qrels/qrels.{base}-dev.tsv", repo_type="dataset"
    )
    judgements = parse_qrels(Path(qrels).read_text(encoding="utf-8").splitlines())
    with open(topics, encoding="utf-8", newline="") as file:
        rows = list(csv.reader(file, delimiter="\t", quoting=csv.QUOTE_NONE))
    # Queries with no relevant passage cannot be scored.
    rows = [r for r in rows if any(judgements.get(r[0], {}).values())]
    rows = sorted(rng.sample(rows, n_queries))
    judged = {doc_id for r in rows for doc_id in judgements[r[0]]}

    kept = []

    def others():
        for doc in _corpus_stream():
            if doc["docid"] in judged:
                kept.append(doc)
            else:
                yield doc

    # The number of judged passages found is only known after the full pass.
    distractors = reservoir_sample(others(), n_docs - len(judged), rng)
    docs = kept + distractors
    rng.shuffle(docs)

    DATA_DIR.mkdir(exist_ok=True)
    with open(DATA_DIR / "corpus.jsonl", "w", encoding="utf-8") as file:
        for doc in docs:
            file.write(json.dumps(doc, ensure_ascii=False) + "\n")
    with open(DATA_DIR / "queries.jsonl", "w", encoding="utf-8") as file:
        for query_id, text in rows:
            relevant = [d for d, label in judgements[query_id].items() if label > 0]
            row = {"id": query_id, "text": text, "relevant": relevant}
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(
        f"{len(docs)} passages ({len(kept)} of {len(judged)} judged found, "
        f"{len(distractors)} random), {len(rows)} queries"
    )


def load() -> Dataset:
    if not (DATA_DIR / "corpus.jsonl").exists():
        raise FileNotFoundError("Run `python -m hybrid_search.cli prepare` first.")
    with open(DATA_DIR / "corpus.jsonl", encoding="utf-8") as file:
        docs = [json.loads(line) for line in file]
    with open(DATA_DIR / "queries.jsonl", encoding="utf-8") as file:
        queries = [json.loads(line) for line in file]
    return Dataset(
        doc_ids=[d["docid"] for d in docs],
        texts=[f"{d['title']}. {d['text']}" for d in docs],
        query_ids=[q["id"] for q in queries],
        queries=[q["text"] for q in queries],
        qrels={q["id"]: set(q["relevant"]) for q in queries},
    )
