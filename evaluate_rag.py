"""Evaluate predeclared questions and record all retrieval and citation evidence."""
import argparse
import json
from pathlib import Path

from documents import load_chunks
from rag import KnowledgeLens

ROOT = Path(__file__).resolve().parent


def run_case(engine, case, k):
    result = engine.ask(case["question"], method="exact", k=k)
    expected = set(case["expected_sources"])
    retrieved = {hit["source"] for hit in result["results"]}
    cited = {citation["source"] for citation in result["citations"]}
    # Mechanical checks are not a substitute for reading the evidence in REPORT.md.
    result.update(case_id=case["id"], expected_sources=case["expected_sources"],
                  expected_answer=case["expected_answer"],
                  expected_sources_retrieved=expected <= retrieved,
                  expected_sources_cited=expected <= cited and bool(expected),
                  expected_abstention=not expected,
                  citation_integrity=all(
                      c["chunk_id"] == result["results"][c["number"]-1]["id"] and
                      c["excerpt"] in " ".join(result["results"][c["number"]-1]["text"].split())
                      for c in result["citations"]))
    return result


def evaluate(corpus):
    cases = json.loads((ROOT / "rag_questions.json").read_text())
    small = KnowledgeLens(load_chunks(corpus, 100, 20))
    baseline = [run_case(small, case, 5) for case in cases]
    # Full factorial comparison, with the same TF-IDF configuration and exact search.
    focus = next(case for case in cases if case["id"] == "multi")
    comparisons = []
    for size, overlap in [(100, 20), (200, 40)]:
        engine = small if size == 100 else KnowledgeLens(load_chunks(corpus, size, overlap))
        for k in (2, 5):
            result = run_case(engine, focus, k)
            result.update(chunk_size=size, overlap=overlap, indexed_chunks=len(engine.chunks))
            comparisons.append(result)
    return {"embedding": "TF-IDF word unigram/bigram, L2, sublinear TF", "search": "exact",
            "default_size": 100, "default_overlap": 20, "default_k": 5,
            "indexed_chunks": len(small.chunks), "excluded_zero_vectors": small.excluded,
            "cases": baseline, "comparisons": comparisons}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/rag_evaluation.json")
    args = parser.parse_args()
    results = evaluate(args.corpus)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for case in results["cases"]:
        print(f"\n{case['case_id']}: {case['question']}\n{case['answer']}\n{case['reason']}")
        for hit in case["results"]:
            print(f"  {hit['score']:.4f} {hit['id']}")
    print("\nComparisons:")
    for case in results["comparisons"]:
        print(f"  {case['chunk_size']}/{case['overlap']}, k={case['k']}: "
              f"abstained={case['abstained']}, expected_sources_cited={case['expected_sources_cited']}")
