"""Download and prepare a reproducible 1536d real LLM embedding benchmark dataset.

Source: Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-100K
(100,000 DBpedia entities embedded with OpenAI text-embedding-3-large, 1536d).

Outputs a standard ann-benchmarks HDF5 file (`train`, `test`, `neighbors`, `distances`,
`attrs["distance"] = "angular"`) with exact brute-force top-100 cosine ground truth.
"""

import argparse
import os
import shutil
import subprocess
import tempfile
import time

import h5py
import numpy as np
import pyarrow.parquet as pq

HF_BASE = (
    "https://huggingface.co/datasets/"
    "Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-100K/"
    "resolve/main/data"
)
SHARDS = [
    "train-00000-of-00003.parquet",
    "train-00001-of-00003.parquet",
    "train-00002-of-00003.parquet",
]


def download_shard(url: str, dst: str) -> None:
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        print(f"  Using cached {dst}")
        return
    print(f"  Downloading {url} -> {dst}", flush=True)
    subprocess.run(["curl", "-fL", "--retry", "3", "-o", dst, url], check=True)


def find_embedding_column(schema) -> str:
    for field in schema:
        if "embedding" in field.name.lower() or "vector" in field.name.lower():
            return field.name
    raise RuntimeError(f"Could not find embedding column in schema: {schema}")


def l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (x / norms).astype(np.float32)


def exact_cosine_topk(train: np.ndarray, test: np.ndarray, k: int = 100, batch_size: int = 256):
    """Exact brute-force cosine top-k using batched matrix multiplication."""
    train_n = l2_normalize(train)
    test_n = l2_normalize(test)
    nq = test_n.shape[0]
    neighbors = np.empty((nq, k), dtype=np.int32)
    distances = np.empty((nq, k), dtype=np.float32)

    for start in range(0, nq, batch_size):
        end = min(start + batch_size, nq)
        sims = test_n[start:end] @ train_n.T  # (B, N)
        # argpartition for top-k largest similarities
        idx_part = np.argpartition(-sims, kth=k - 1, axis=1)[:, :k]
        row_idx = np.arange(end - start)[:, None]
        sim_part = sims[row_idx, idx_part]
        order = np.argsort(-sim_part, axis=1)
        top_idx = idx_part[row_idx, order]
        top_sim = sim_part[row_idx, order]
        neighbors[start:end] = top_idx.astype(np.int32)
        distances[start:end] = (1.0 - top_sim).astype(np.float32)

    return neighbors, distances


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare 1536d OpenAI DBpedia HDF5 dataset")
    parser.add_argument(
        "--output",
        default="bench/datasets/dbpedia-openai-1536-angular.hdf5",
        help="Output HDF5 path",
    )
    parser.add_argument("--queries", type=int, default=2000, help="Held-out query count")
    parser.add_argument("--k", type=int, default=100, help="Ground truth neighbors per query")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic split seed")
    parser.add_argument("--cache-dir", default=None, help="Optional parquet cache directory")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    cleanup_cache = args.cache_dir is None
    cache_dir = args.cache_dir or tempfile.mkdtemp(prefix="dbpedia_1536_")

    t0 = time.perf_counter()
    try:
        os.makedirs(cache_dir, exist_ok=True)
        arrays = []
        col_name = None
        for shard in SHARDS:
            local = os.path.join(cache_dir, shard)
            download_shard(f"{HF_BASE}/{shard}", local)
            pf = pq.ParquetFile(local)
            if col_name is None:
                col_name = find_embedding_column(pf.schema_arrow)
                print(f"  Reading column '{col_name}'", flush=True)
            table = pf.read(columns=[col_name])
            col = table.column(0).combine_chunks()
            # Fixed/variable list of float -> flat contiguous float32 matrix
            n_rows = len(col)
            flat = col.values.to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
            dim = flat.size // n_rows
            mat = np.ascontiguousarray(flat.reshape(n_rows, dim), dtype=np.float32)
            arrays.append(mat)
            print(f"  Loaded {shard}: {mat.shape}", flush=True)

        all_vecs = np.vstack(arrays)
        del arrays
        n_total, dim = all_vecs.shape
        print(f"Total loaded: {n_total:,} x {dim} ({all_vecs.nbytes / 1e6:.1f} MB)", flush=True)

        # Deterministic permutation to split held-out queries cleanly
        rng = np.random.default_rng(args.seed)
        perm = rng.permutation(n_total)
        test_idx = perm[: args.queries]
        train_idx = perm[args.queries :]

        test = np.ascontiguousarray(all_vecs[test_idx], dtype=np.float32)
        train = np.ascontiguousarray(all_vecs[train_idx], dtype=np.float32)
        del all_vecs

        print(f"Computing exact brute-force top-{args.k} cosine ground truth for {test.shape[0]:,} queries...", flush=True)
        t_gt = time.perf_counter()
        neighbors, distances = exact_cosine_topk(train, test, k=args.k)
        print(f"Ground truth computed in {time.perf_counter() - t_gt:.2f}s", flush=True)

        with h5py.File(args.output, "w") as f:
            f.attrs["distance"] = "angular"
            f.attrs["source"] = "Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-100K"
            f.attrs["seed"] = args.seed
            f.create_dataset("train", data=train, dtype=np.float32)
            f.create_dataset("test", data=test, dtype=np.float32)
            f.create_dataset("neighbors", data=neighbors, dtype=np.int32)
            f.create_dataset("distances", data=distances, dtype=np.float32)

        size_mb = os.path.getsize(args.output) / (1024 * 1024)
        print(
            f"Wrote {args.output} ({size_mb:.1f} MB): "
            f"train={train.shape}, test={test.shape}, neighbors={neighbors.shape} "
            f"in {time.perf_counter() - t0:.1f}s",
            flush=True,
        )
    finally:
        if cleanup_cache:
            shutil.rmtree(cache_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
