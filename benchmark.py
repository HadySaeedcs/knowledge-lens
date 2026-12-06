"""Fixed-seed exact/HNSW benchmark, including a real query trace."""
import argparse
import json
import platform
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from threadpoolctl import threadpool_limits

from search import ExactIndex, HNSWIndex, normalize


def benchmark():
    seed, n, dimensions, queries, k, M = 42, 1000, 64, 10, 10, 8
    rng = np.random.default_rng(seed)
    vectors = normalize(rng.normal(size=(n, dimensions)))
    query_vectors = normalize(rng.normal(size=(queries, dimensions)))
    with threadpool_limits(limits=1):
        exact = ExactIndex(vectors)
        start = perf_counter_ns()
        graph = HNSWIndex(vectors, M=M, seed=seed)
        build_ms = (perf_counter_ns() - start) / 1e6
        settings = [("exact", exact.search, {}), ("hnsw_ef10", graph.search, {"ef": 10}),
                    ("hnsw_ef50", graph.search, {"ef": 50})]
        reference = [{h.index for h in exact.search(q, k)} for q in query_vectors]
        rows = []
        for label, method, kwargs in settings:
            method(query_vectors[0], k, **kwargs)  # Warm up outside measurement.
            times, recalls = [], []
            for q, expected in zip(query_vectors, reference):
                start = perf_counter_ns()
                hits = method(q, k, **kwargs)
                times.append((perf_counter_ns() - start) / 1e6)
                recalls.append(len(expected & {hit.index for hit in hits}) / k)
            rows.append({"setting": label, "mean_recall_at_10": float(np.mean(recalls)),
                         "mean_query_ms": float(np.mean(times)), "recalls": recalls,
                         "query_times_ms": times})
        trace = {}
        graph.search(query_vectors[0], k, ef=10, trace=trace)
        trace["exact_result_ids"] = [h.index for h in exact.search(query_vectors[0], k)]
    return {"seed": seed, "vectors": n, "dimensions": dimensions, "queries": queries,
            "k": k, "M": M, "hnsw_build_ms": build_ms, "platform": platform.platform(),
            "numpy": np.__version__, "blas_threads": 1, "results": rows, "trace": trace}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/benchmark.json"))
    args = parser.parse_args()
    results = benchmark()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    for row in results["results"]:
        print(f"{row['setting']:12} recall@10={row['mean_recall_at_10']:.3f}  mean={row['mean_query_ms']:.4f} ms")
    print(f"HNSW construction: {results['hnsw_build_ms']:.2f} ms")
    print("Trace:", json.dumps(results["trace"], indent=2))
