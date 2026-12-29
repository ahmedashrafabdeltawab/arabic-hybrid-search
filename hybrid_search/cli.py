"""Command line: prepare | evaluate | search "سؤال"."""

import argparse
import sys

from . import data


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="hybrid_search")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="download MIRACL Arabic, build the subset")
    prepare.add_argument("--queries", type=int, default=1000)
    prepare.add_argument("--passages", type=int, default=50_000)
    commands.add_parser("evaluate", help="score all systems and write results/")
    search = commands.add_parser("search", help="run one query through the full pipeline")
    search.add_argument("query")
    search.add_argument("-k", type=int, default=5)
    args = parser.parse_args()

    if args.command == "prepare":
        data.build(args.queries, args.passages)
        return

    # Imported late so `prepare` and `--help` do not wait for torch to load.
    if args.command == "evaluate":
        from .evaluate import print_report, run

        print_report(run())
        return

    from .evaluate import POOL, RERANK_DEPTH
    from .retrievers import BM25Retriever, DenseRetriever, Reranker, hybrid
    from .text import tokenize_arabic

    texts = data.load().texts
    lexical = BM25Retriever(texts, tokenize_arabic).search(args.query, POOL)
    semantic = DenseRetriever(texts).search(args.query, POOL)
    fused = hybrid(lexical, semantic)[:RERANK_DEPTH]
    for rank, i in enumerate(Reranker(texts).rerank(args.query, fused)[: args.k], start=1):
        print(f"{rank}. {texts[i][:300]}\n")


if __name__ == "__main__":
    main()
