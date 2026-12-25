"""Quantized FAISS benchmark runner (HNSWSQ8+Refine, IVFPQFastScan+Refine, IVFRaBitQFastScan+Refine).

Build: N threads, query: 1 thread.
"""

import argparse
import os
import sys
import time

import faiss
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import add_common_args, dataset_metric, parse_efs, prepare, run_sweep, save_results


def normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (x / norms).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Quantized FAISS recall/QPS benchmark")
    add_common_args(parser)
    parser.add_argument(
        "--mode",
        choices=["hnsw_sq8", "ivfpqfs", "ivfrabitqfs"],
        default="hnsw_sq8",
    )
    parser.add_argument("--k-factor", type=float, default=6.0, help="Refine rerank factor")
    parser.add_argument("--pq-m", type=int, default=0, help="PQ subspace count for ivfpqfs (0 = dim // 2)")
    args = parser.parse_args()

    train, test, truth = prepare(args)
    n, dim = train.shape
    ds_metric = dataset_metric(args.dataset)
    is_l2 = ds_metric == "euclidean"
    faiss_metric = faiss.METRIC_L2 if is_l2 else faiss.METRIC_INNER_PRODUCT
    train_n = np.ascontiguousarray(train, dtype=np.float32) if is_l2 else normalize(train)
    test_n = np.ascontiguousarray(test, dtype=np.float32) if is_l2 else normalize(test)

    faiss.omp_set_num_threads(args.build_threads)
    t0 = time.perf_counter()

    if args.mode == "hnsw_sq8":
        base = faiss.IndexHNSWSQ(dim, faiss.ScalarQuantizer.QT_8bit, args.m, faiss_metric)
        base.hnsw.efConstruction = args.ef_construction
        index = faiss.IndexRefineFlat(base)
        index.k_factor = args.k_factor
        index.train(train_n)
        index.add(train_n)
        build_s = time.perf_counter() - t0
        faiss.omp_set_num_threads(1)

        def set_ef(ef):
            base.hnsw.efSearch = ef

        def search_fn(q, k):
            _, ids = index.search(q.reshape(1, -1), k)
            return ids[0]

        efs = parse_efs(args.efs)
        name = "faiss-hnsw-sq8"
        params = {"mode": args.mode, "metric": ds_metric, "m": args.m, "ef_construction": args.ef_construction,
                  "k_factor": args.k_factor, "build_threads": args.build_threads}
    elif args.mode == "ivfpqfs":
        nlist = min(4096, max(256, int(np.sqrt(n) * 4)))
        # PQ4x4 with M = dim // 2 (or user override)
        pq_m = args.pq_m if args.pq_m > 0 else (dim // 2)
        quantizer = faiss.IndexFlatL2(dim) if is_l2 else faiss.IndexFlatIP(dim)
        base = faiss.IndexIVFPQFastScan(quantizer, dim, nlist, pq_m, 4, faiss_metric)
        index = faiss.IndexRefineFlat(base)
        index.k_factor = args.k_factor
        index.train(train_n)
        index.add(train_n)
        build_s = time.perf_counter() - t0
        faiss.omp_set_num_threads(1)

        def set_ef(nprobe):
            base.nprobe = nprobe

        def search_fn(q, k):
            _, ids = index.search(q.reshape(1, -1), k)
            return ids[0]

        efs = [p for p in [8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768] if p <= nlist]
        name = "faiss-ivfpqfs"
        params = {"mode": args.mode, "metric": ds_metric, "nlist": nlist, "pq_m": pq_m,
                  "k_factor": args.k_factor, "build_threads": args.build_threads}
    else:  # ivfrabitqfs
        nlist = min(4096, max(256, int(np.sqrt(n) * 4)))
        # Rotate + IVFRaBitQFastScan + RefineFlat via factory
        index = faiss.index_factory(dim, f"RR{dim},IVF{nlist},RaBitQfs,Refine(Flat)", faiss_metric)
        index.train(train_n)
        index.add(train_n)
        build_s = time.perf_counter() - t0
        faiss.omp_set_num_threads(1)

        ps = faiss.ParameterSpace()

        def set_ef(nprobe):
            ps.set_index_parameter(index, "nprobe", nprobe)
            ps.set_index_parameter(index, "k_factor_rf", args.k_factor)

        def search_fn(q, k):
            _, ids = index.search(q.reshape(1, -1), k)
            return ids[0]

        efs = [p for p in [16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768] if p <= nlist]
        name = "faiss-ivfrabitqfs"
        params = {"mode": args.mode, "metric": ds_metric, "nlist": nlist,
                  "k_factor": args.k_factor, "build_threads": args.build_threads}

    print(f"Built {name} in {build_s:.2f}s ({n / build_s:,.0f} vec/s)")
    results = run_sweep(search_fn, set_ef, efs, test_n, truth, args.k)
    save_results(name, args.dataset, build_s, n, args.k, params, results)


if __name__ == "__main__":
    main()
