"""Google ScaNN benchmark runner. Build: N threads, query: 1 thread.

Uses ScaNN's standard ann-benchmarks configuration:
tree partitioning + 4-bit anisotropic vector quantization (AH) + exact f32 reorder.
"""

import argparse
import os
import sys
import time

import numpy as np
import scann

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import add_common_args, dataset_metric, prepare, save_results


def normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (x / norms).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="ScaNN recall/QPS benchmark")
    add_common_args(parser)
    parser.add_argument("--num-leaves", type=int, default=2000)
    parser.add_argument("--aq-threshold", type=float, default=0.2)
    args = parser.parse_args()

    train, test, truth = prepare(args)
    n, dim = train.shape
    ds_metric = dataset_metric(args.dataset)
    is_l2 = ds_metric == "euclidean"
    train_n = np.ascontiguousarray(train, dtype=np.float32) if is_l2 else normalize(train)
    test_n = np.ascontiguousarray(test, dtype=np.float32) if is_l2 else normalize(test)
    scann_metric = "squared_l2" if is_l2 else "dot_product"

    num_leaves = min(args.num_leaves, max(100, int(np.sqrt(n) * 3)))
    print(f"Building ScaNN (metric={scann_metric}, leaves={num_leaves}, aq={args.aq_threshold}, threads={args.build_threads})...")
    t0 = time.perf_counter()
    builder = scann.scann_ops_pybind.builder(train_n, args.k, scann_metric).tree(
        num_leaves=num_leaves,
        num_leaves_to_search=100,
        training_sample_size=min(n, 250_000),
    )
    if is_l2:
        builder = builder.score_ah(2)
    else:
        builder = builder.score_ah(2, anisotropic_quantization_threshold=args.aq_threshold)
    searcher = builder.reorder(100).build()
    build_s = time.perf_counter() - t0
    print(f"Built in {build_s:.2f}s ({n / build_s:,.0f} vec/s)")

    # Sweep (leaves_to_search, pre_reorder_num_neighbors) along Pareto frontier
    configs = [
        (10, 40),
        (20, 60),
        (35, 100),
        (50, 150),
        (80, 200),
        (120, 300),
        (180, 400),
        (260, 500),
        (400, 700),
        (600, 1000),
        (900, 1500),
    ]
    results = []
    nq = test_n.shape[0]
    for leaves, reorder in configs:
        if leaves > num_leaves:
            continue
        # Warmup
        searcher.search(test_n[0], final_num_neighbors=args.k,
                        pre_reorder_num_neighbors=reorder, leaves_to_search=leaves)
        latencies = np.empty(nq, dtype=np.float64)
        total_recall = 0.0
        counted = 0
        t_total0 = time.perf_counter()
        for i in range(nq):
            t1 = time.perf_counter()
            ids, _ = searcher.search(
                test_n[i],
                final_num_neighbors=args.k,
                pre_reorder_num_neighbors=reorder,
                leaves_to_search=leaves,
            )
            latencies[i] = time.perf_counter() - t1
            gt = truth[i]
            if not gt:
                continue
            found = len(set(int(v) for v in ids) & gt)
            total_recall += found / len(gt)
            counted += 1
        elapsed = time.perf_counter() - t_total0
        recall = total_recall / max(counted, 1)
        row = {
            "ef": leaves,
            "reorder": reorder,
            "recall": round(recall, 5),
            "qps": round(nq / elapsed, 1),
            "avg_us": round(float(np.mean(latencies)) * 1e6, 1),
            "p95_us": round(float(np.percentile(latencies, 95)) * 1e6, 1),
            "p99_us": round(float(np.percentile(latencies, 99)) * 1e6, 1),
        }
        results.append(row)
        print(
            f"  leaves={leaves:>4} reorder={reorder:>4}  recall@{args.k}={recall*100:6.2f}%  "
            f"qps={row['qps']:>10,.0f}  avg={row['avg_us']:>8,.0f}us  p99={row['p99_us']:>8,.0f}us",
            flush=True,
        )

    save_results(
        "scann",
        args.dataset,
        build_s,
        n,
        args.k,
        {"num_leaves": num_leaves, "aq_threshold": args.aq_threshold},
        results,
    )


if __name__ == "__main__":
    main()
