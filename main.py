"""Run a question or import the course's guide files from a ZIP archive."""
import argparse
from pathlib import Path

from documents import acquire_from_zip, load_chunks
from rag import KnowledgeLens

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="?", help="Natural-language question")
    parser.add_argument("--corpus", type=Path, default=ROOT, help="Directory containing labs/")
    parser.add_argument("--import-zip", type=Path, help="Extract only the required Markdown guides")
    parser.add_argument("--method", choices=["exact", "hnsw"], default="exact")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--M", type=int, default=8)
    parser.add_argument("--ef", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--chunk-size", type=int, default=100)
    parser.add_argument("--overlap", type=int, default=20)
    parser.add_argument("--min-similarity", type=float, default=0.05)
    parser.add_argument("--min-coverage", type=float, default=1.0)
    parser.add_argument("--diagnostic", action="store_true")
    args = parser.parse_args()
    try:
        if args.import_zip:
            acquire_from_zip(args.import_zip, args.corpus)
            print(f"Imported guide files into {args.corpus}")
        if not args.question:
            if args.import_zip:
                return
            parser.error("Supply a question or --import-zip")
        engine = KnowledgeLens(load_chunks(args.corpus, args.chunk_size, args.overlap), args.M, args.seed)
        result = engine.ask(args.question, args.method, args.k, args.ef,
                            args.min_similarity, args.min_coverage, args.diagnostic)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"Search: {args.method} | indexed chunks: {len(engine.chunks)} | excluded zero vectors: {engine.excluded}")
    if args.diagnostic:
        for rank, hit in enumerate(result["results"], 1):
            print(f"[{rank}] {hit['id']} | cosine={hit['score']:.4f}\n{hit['heading']}\n{hit['text']}\n")
    print("\nAnswer:\n" + result["answer"])
    print("\nEvidence decision: " + result["reason"])
    if result["citations"]:
        print("\nSources:")
        for citation in result["citations"]:
            print(f"[{citation['number']}] {citation['chunk_id']}")


if __name__ == "__main__":
    main()
