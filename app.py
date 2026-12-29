"""Streamlit demo: compare the search systems side by side on one Arabic question."""

import html
import time

import streamlit as st

from hybrid_search.data import load
from hybrid_search.evaluate import POOL, RERANK_DEPTH
from hybrid_search.retrievers import BM25Retriever, DenseRetriever, Reranker, hybrid
from hybrid_search.text import tokenize_arabic, tokenize_raw

SHOWN = 5

st.set_page_config(page_title="Arabic Hybrid Search", page_icon="🔎", layout="wide")
st.markdown(
    """<style>
    .hit {direction: rtl; text-align: right; border: 1px solid #8884; border-radius: 8px;
          padding: 10px 14px; margin-bottom: 10px; font-size: 15px; line-height: 1.7}
    .hit.relevant {border: 2px solid #1a9a5b; background: #1a9a5b18}
    .tag {color: #1a9a5b; font-weight: 700}
    .block-container {padding-top: 2rem}
    h3 {font-size: 1.35rem !important}
    input[type=text] {direction: rtl; font-size: 20px}
    </style>""",
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading indexes and models...")
def load_pipeline():
    data = load()
    raw = BM25Retriever(data.texts, tokenize_raw)
    arabic = BM25Retriever(data.texts, tokenize_arabic)
    dense = DenseRetriever(data.texts)
    reranker = Reranker(data.texts)
    # The first call on a GPU is slow; do it here so displayed timings are typical.
    reranker.rerank(data.queries[0], dense.search(data.queries[0], RERANK_DEPTH))
    return data, raw, arabic, dense, reranker


def timed(function, *args):
    start = time.perf_counter()
    result = function(*args)
    return result, (time.perf_counter() - start) * 1000


data, raw, arabic, dense, reranker = load_pipeline()

st.title("Arabic Hybrid Search")
st.caption(
    f"{len(data.texts):,} Arabic Wikipedia passages from MIRACL. "
    "A green frame marks a passage that human annotators judged relevant."
)
query = st.text_input("Question", placeholder="اكتب سؤالك هنا").strip()

if query:
    baseline, t_raw = timed(raw.search, query, POOL)
    lexical, t_lexical = timed(arabic.search, query, POOL)
    semantic, t_dense = timed(dense.search, query, POOL)
    fused, t_fuse = timed(hybrid, lexical, semantic)
    reranked, t_rerank = timed(reranker.rerank, query, fused[:RERANK_DEPTH])
    t_hybrid = t_lexical + t_dense + t_fuse

    # Judgements exist only for the benchmark's own questions.
    relevant = next(
        (data.qrels[i] for i, q in zip(data.query_ids, data.queries, strict=True) if q == query),
        set(),
    )
    columns = st.columns(3)
    for column, name, ranking, elapsed in (
        (columns[0], "Baseline: BM25", baseline, t_raw),
        (columns[1], "Dense: bge-m3", semantic, t_dense),
        (columns[2], "Hybrid + reranker", reranked, t_hybrid + t_rerank),
    ):
        with column:
            st.subheader(name)
            st.caption(f"{elapsed:.0f} ms")
            if not ranking:
                st.info("No passage shares a word with this question.")
            for rank, i in enumerate(ranking[:SHOWN], start=1):
                hit = data.doc_ids[i] in relevant
                text = html.escape(data.texts[i][:260])
                st.markdown(
                    f'<div class="hit {"relevant" if hit else ""}">'
                    f"{'<span class=tag>✓ </span>' if hit else ''}<b>{rank}.</b> {text}…</div>",
                    unsafe_allow_html=True,
                )
