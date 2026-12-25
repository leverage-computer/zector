<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/zector-dark.svg">
    <img src="docs/assets/zector-light.svg" alt="Zector" height="64">
  </picture>
</h1>

<p align="center">Embedded vector search in Zig with zero third-party dependencies.</p>

<p align="center">
  <a href="https://leverage.computer/"><img src="https://leverage.computer/icon.svg" alt="" height="20" align="texttop"></a>&nbsp; Made by the team at <strong><a href="https://leverage.computer/">Leverage</a></strong>, the AI-native operating system for startups
</p>

<p align="center">
  <a href="build.zig.zon"><img alt="Minimum Zig version 0.14.0" src="https://img.shields.io/badge/Zig-0.14.0%2B-13703a?style=flat-square&amp;labelColor=1d1b16"></a>
  <a href="src/fastscan.zig"><img alt="FastScan search" src="https://img.shields.io/badge/search-FastScan-13703a?style=flat-square&amp;labelColor=1d1b16"></a>
  <a href="zector.py"><img alt="Python bindings" src="https://img.shields.io/badge/bindings-Python-13703a?style=flat-square&amp;labelColor=1d1b16"></a>
  <a href="LICENSE"><img alt="Apache 2.0 License" src="https://img.shields.io/badge/license-Apache%202.0-13703a?style=flat-square&amp;labelColor=1d1b16"></a>
</p>

## Benchmarks

At 90% recall@10, Zector handled **6,236 queries per second** on nytimes-256 and **3,919** on glove-100. It had the highest throughput at both 90% and 95% recall@10 among the engines that reached each target in these runs.

![Single-thread QPS at 90% and 95% recall@10. Zector led on both datasets. Higher is better. The tables below give every result.](docs/assets/benchmarks.svg)

We ran 10,000 queries on one thread per [ANN Benchmarks](https://github.com/erikbern/ann-benchmarks) dataset, using the full index and exact ground truth. The machine had an 8-core Intel Xeon with AVX-512 and 15 GB of RAM. Builds used eight threads.

The tables show queries per second (QPS) interpolated along each engine’s Pareto frontier. A dash means the engine did not reach that recall target. NGT-qg ran out of memory building the glove-100 index.

### nytimes-256-angular — 290,000 vectors

| engine | build (s) | QPS @ 90% recall | QPS @ 95% recall |
|---|---:|---:|---:|
| **zector (FastScan)** | **50.4** | **6,236** | **2,453** |
| ngt-qg (AVX-512) | 450.1 | 3,694 | 1,693 |
| faiss-hnsw-sq8 + refine | 35.2 | 1,948 | 502 |
| faiss-ivfpqfs + refine | 37.4 | 1,800 | 782 |
| scann | 17.1 | 851 | 474 |
| usearch (i8) | 38.0 | 367 | — |

### glove-100-angular — 1,183,514 vectors

| engine | build (s) | QPS @ 90% recall | QPS @ 95% recall |
|---|---:|---:|---:|
| **zector (FastScan)** | **190.9** | **3,919** | **2,197** |
| faiss-ivfpqfs + refine | 107.1 | 2,322 | 1,019 |
| scann | 15.2 | 1,840 | 908 |
| faiss-hnsw-sq8 + refine | 432.8 | 482 | — |
| usearch (i8) | 183.4 | — | — |

See the [engine configurations and full recall curves](bench/BASELINE.md).

### Reproduce it

```bash
python3 -m venv bench/.venv && bench/.venv/bin/pip install -r bench/requirements.txt
mkdir -p bench/datasets
curl -fL -o bench/datasets/nytimes-256-angular.hdf5 https://ann-benchmarks.com/nytimes-256-angular.hdf5
curl -fL -o bench/datasets/glove-100-angular.hdf5 https://ann-benchmarks.com/glove-100-angular.hdf5
bench/run_all.sh
```

The suite runs engines sequentially and defaults to `f32` for USearch. To match the `i8` rows above, rerun USearch with the following settings. This replaces its default results in `bench/results/`.

```bash
for dataset in nytimes-256-angular glove-100-angular; do
  bench/.venv/bin/python bench/bench_usearch.py --dataset "bench/datasets/$dataset.hdf5" \
    --dtype i8 --build-threads 8 --efs 32,64,96,128,192,256,384,512
done
bench/.venv/bin/python bench/report.py
```

## Why it's fast

The search path is an **inline 4-bit FastScan quantized graph with adaptive early stop and 2-stage rerank**:

```
Query → normalize → 2-round FWHT rotation → 8-bit L2 Query LUT
   │
   ▼
Greedy upper-layer descent                (AVX-512 VNNI / NEON sdot scaled int8)
   ▼
Layer-0 inline FastScan search            (16 neighbors/block, vpshufb/tbl, adaptive ε)
   ▼
Stage-1 int8 rerank (~256 survivors)      (AVX-512 VNNI vpdpbusd / NEON sdot)
   ▼
Stage-2 exact f32 rerank (top 32)         (SIMD dot, prefetched)
   ▼
Top-k
```

- **Inline 4-bit PQ4 FastScan (`src/fastscan.zig`)** — after a 2-round orthogonal Fast Walsh-Hadamard Transform (FWHT), every node's layer-0 neighbors are packed into cache-line-aligned 16-neighbor transposed blocks storing neighbor IDs alongside their 4-bit PQ codes. One sequential prefetch loads all 16 neighbors' codes at once; AVX-512BW (`vpshufb`), AVX2, or NEON (`tbl`) scores all 16 in registers without random memory chases.
- **Exact L2² LUTs with outlier clamping** — 2D subspace squared-L2 LUTs eliminate centroid-norm bias and clamp outlier spans (`2.2 × mean_span`) into full 8-bit `[0..255]` LUT entries.
- **Adaptive `ε` early termination** — reallocates search hops from easy queries to hard queries based on the running `k_ref`-th candidate's L2² distance ratio, decoupling insertion cutoff from expansion stop.
- **Two-stage rerank** — AVX-512 VNNI (`vpdpbusd`) / NEON (`sdot`) scaled int8 filters ~256 PQ4 survivors down to ~32 candidates before exact f32 rerank.
- **Cache-optimal layout + THP** — BFS node reordering, 8-byte `LinearPool` + flat dirty-word bitset visited tracking, Linux 2MB Transparent Huge Pages (`MADV_HUGEPAGE`), and double-buffered block prefetching.
- **Race-free parallel int8 construction** — scaled int8 kernels during graph build, `hnswlib`-style exclusive lock on `max_level` promotion, sequential 256-node core warmup, and diversity heuristic pruning on overflow.

## Quick start

```bash
zig build run -Doptimize=ReleaseFast        # demo
zig build test                              # tests
zig build shared -Doptimize=ReleaseFast     # libzector for the Python binding
```

```python
from zector import ZectorDB
import numpy as np

db = ZectorDB(dim=256, max_elements=1_000_000, m=24, ef_construction=200)
db.add_batch(vectors, metadata=[{"tenant": "acme", "ts": i} for i in range(len(vectors))])
db.build_index()               # quantized codes + FastScan graph layout
db.set_search_ef(128)          # recall/speed knob
ids, dists = db.search(query, k=10)

# Filtered search (exact SIMD at low selectivity, inline-filtered FastScan otherwise)
ids, dists = db.search(query, k=10, filter={"tenant": "acme", "ts": {">=": 1000}})

# True incremental updates & deletes without rebuilding FastScan
new_id = db.add(vec, metadata={"tenant": "acme", "ts": 999_999})
db.update(new_id, updated_vec)
db.delete(old_id)
db.compact()                   # optional: reclaim tombstones & fold delta into FastScan

db.save("index.zector")        # atomic single-file snapshot (vectors + graph + metadata)
db = ZectorDB.load("index.zector")  # instant zero-copy mmap open
```

Storage modes: `-Dstorage=f32` (default), `-Dstorage=f16`, `-Dstorage=sq8` (int8, lowest memory).

Environment: `ZECTOR_MAX_THREADS=N` caps build threads.

## Methodology notes

- Each runner uses the [shared dataset loader and load-average check](bench/common.py). The [report generator](bench/report.py) interpolates QPS between measured recall points.
- Zector, FAISS HNSW-SQ8 and USearch use `M=24` and `ef_construction=200`. Other indexes use their own build parameters. Hardware and tuning can change the rankings.
- The [recall regression check](bench/check_recall.py) uses a 50,000-vector subset of nytimes-256. The tables above use the full datasets.

## Status & roadmap

- [x] Compare single-thread search throughput at 90% and 95% recall@10 on nytimes-256 and glove-100
- [x] Reduce Zector’s nytimes-256 build time from 99.4 s to 50.4 s
- [x] Instant zero-copy `mmap` `save()` / `load()` (single-file `.zector` format)
- [x] Filtered search (metadata tags, numeric ranges, compound predicates, `allowed_ids`) and true incremental updates/deletes
- [ ] SIFT-128 (euclidean) support and benchmark

Contributions welcome — especially benchmark results from other machines.

## License

Licensed under the [Apache 2.0 License](LICENSE).
