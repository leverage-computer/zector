"""NGT-qg (Quantized Graph) benchmark runner.

Uses NGT + QBG with the exact ann-benchmarks.com NGT-qg construction and query
pipeline (`ngt create -e0.02` -> `reconstruct-graph -mS` -> `qbg build-qg`).
Build: multi-threaded, query: 1 thread.
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time

import ngtpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import add_common_args, dataset_metric, prepare, save_results


def normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    zero = norms[:, 0] == 0
    norms[zero] = 1.0
    out = (x / norms).astype(np.float32)
    if np.any(zero):
        # Under L2 (-D2), the zero vector sits at distance 1.0 from every unit
        # vector (closer than any real neighbor with cosine < 0.5). Place
        # zero-norm rows at norm 3.0 so their L2 distance to any unit query is
        # >= 2.0 while preserving 0..N-1 ID alignment and tiny per-dim values.
        out[zero] = np.float32(3.0 / np.sqrt(x.shape[1]))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="NGT-qg recall/QPS benchmark")
    add_common_args(parser)
    parser.add_argument("--edge-size", type=int, default=100)
    parser.add_argument("--outdegree", type=int, default=64)
    parser.add_argument("--indegree", type=int, default=120)
    parser.add_argument("--max-edges", type=int, default=96)
    parser.add_argument("--build-epsilon", type=float, default=0.02)
    parser.add_argument("--shortcut-reduction", action="store_true", default=False)
    parser.add_argument("--anng-path", type=str, default=None, help="Reuse prebuilt ANNG directory")
    parser.add_argument("--anng-build-s", type=float, default=0.0, help="Prebuilt ANNG build time (s)")
    parser.add_argument("--sample", type=int, default=4000)
    args = parser.parse_args()

    train, test, truth = prepare(args)
    n, dim = train.shape
    ds_metric = dataset_metric(args.dataset)
    is_l2 = ds_metric == "euclidean"
    train_n = np.ascontiguousarray(train, dtype=np.float32) if is_l2 else normalize(train)
    test_n = np.ascontiguousarray(test, dtype=np.float32) if is_l2 else normalize(test)

    bin_dir = os.path.dirname(sys.executable)
    ngt_bin = os.path.join(bin_dir, "ngt")
    qbg_bin = os.path.join(bin_dir, "qbg")

    tmpdir = tempfile.mkdtemp(prefix="ngtqg_")
    try:
        anng_path = args.anng_path or os.path.join(tmpdir, "anng")
        onng_path = os.path.join(tmpdir, "onng")

        print(
            f"Building NGT-qg (threads={args.build_threads}, edge={args.edge_size}, "
            f"out={args.outdegree}, in={args.indegree}, max_edges={args.max_edges}, "
            f"eps={args.build_epsilon}, shortcut_reduction={args.shortcut_reduction})...",
            flush=True,
        )
        t0 = time.perf_counter()

        if args.anng_path is None:
            # Use L2 (-D2) on L2-normalized vectors: exact monotone equivalent of angular
            # distance without skipping zero-norm rows in nytimes-256-angular.
            subprocess.run(
                [
                    ngt_bin,
                    "create",
                    "-it",
                    f"-p{args.build_threads}",
                    "-b500",
                    "-ga",
                    "-of",
                    "-D2",
                    f"-d{dim}",
                    f"-E{args.edge_size}",
                    "-S40",
                    f"-e{args.build_epsilon}",
                    "-P0",
                    "-B30",
                    "-T4",
                    anng_path,
                ],
                check=True,
            )
            idx = ngtpy.Index(path=anng_path)
            idx.batch_insert(train_n, num_threads=args.build_threads, debug=False)
            idx.save()
            idx.close()
            t_anng = time.perf_counter() - t0
            print(f"  ANNG built in {t_anng:.1f}s", flush=True)
        else:
            t_anng = args.anng_build_s
            print(f"  Reusing prebuilt ANNG at {anng_path} (recorded build={t_anng:.1f}s)", flush=True)

        t1 = time.perf_counter()
        opt = ngtpy.Optimizer(
            num_of_outgoings=args.outdegree,
            num_of_incomings=args.indegree,
            log_disabled=True,
        )
        opt.set_processing_modes(
            shortcut_reduction=args.shortcut_reduction,
            search_parameter_optimization=False,
            prefetch_parameter_optimization=False,
            accuracy_table_generation=False,
        )
        opt.execute(anng_path, onng_path)
        print(f"  ONNG reconstructed in {time.perf_counter() - t1:.1f}s", flush=True)

        t2 = time.perf_counter()
        subprocess.run([qbg_bin, "create-qg", onng_path], check=True)
        subprocess.run(
            [
                qbg_bin,
                "build-qg",
                f"-o{args.sample}",
                "-M6",
                "-ib",
                "-I400",
                "-Gz",
                "-Pn",
                f"-E{args.max_edges}",
                onng_path,
            ],
            check=True,
        )
        print(f"  QG built in {time.perf_counter() - t2:.1f}s", flush=True)

        build_s = (time.perf_counter() - t0) + (args.anng_build_s if args.anng_path else 0.0)
        print(f"Built NGT-qg in {build_s:.2f}s ({n / build_s:,.0f} vec/s)", flush=True)

        qidx = ngtpy.QuantizedIndex(onng_path, args.max_edges)
        qidx.set_with_distance(False)

        # Standard ann-benchmarks NGT-qg Pareto sweep: (epsilon, result_expansion)
        configs = [
            (-0.02, 1.5),
            (-0.02, 2.0),
            (0.00, 1.5),
            (0.00, 2.0),
            (0.00, 3.0),
            (0.00, 5.0),
            (0.02, 2.0),
            (0.02, 3.0),
            (0.02, 5.0),
            (0.04, 3.0),
            (0.04, 5.0),
            (0.06, 5.0),
            (0.08, 6.0),
            (0.10, 8.0),
            (0.12, 10.0),
        ]
        results = []
        nq = test_n.shape[0]
        for eps, exp in configs:
            qidx.set(epsilon=eps, result_expansion=exp)
            qidx.search(test_n[0], args.k)
            latencies = np.empty(nq, dtype=np.float64)
            total_recall = 0.0
            counted = 0
            t_total0 = time.perf_counter()
            for i in range(nq):
                ts = time.perf_counter()
                ids = qidx.search(test_n[i], args.k)
                latencies[i] = time.perf_counter() - ts
                gt = truth[i]
                if not gt:
                    continue
                found = len(set(int(v) for v in ids) & gt)
                total_recall += found / len(gt)
                counted += 1
            elapsed = time.perf_counter() - t_total0
            recall = total_recall / max(counted, 1)
            row = {
                "ef": round((eps + 1.0) * 1000),
                "epsilon": eps,
                "expansion": exp,
                "recall": round(recall, 5),
                "qps": round(nq / elapsed, 1),
                "avg_us": round(float(np.mean(latencies)) * 1e6, 1),
                "p95_us": round(float(np.percentile(latencies, 95)) * 1e6, 1),
                "p99_us": round(float(np.percentile(latencies, 99)) * 1e6, 1),
            }
            results.append(row)
            print(
                f"  eps={eps:+5.2f} exp={exp:4.1f}  recall@{args.k}={recall*100:6.2f}%  "
                f"qps={row['qps']:>10,.0f}  avg={row['avg_us']:>8,.0f}us  p99={row['p99_us']:>8,.0f}us",
                flush=True,
            )

        save_results(
            "ngt-qg",
            args.dataset,
            build_s,
            n,
            args.k,
            {
                "edge_size": args.edge_size,
                "outdegree": args.outdegree,
                "indegree": args.indegree,
                "max_edges": args.max_edges,
                "build_epsilon": args.build_epsilon,
                "shortcut_reduction": args.shortcut_reduction,
                "sample": args.sample,
            },
            results,
        )
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    main()
