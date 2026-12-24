# Benchmark results — Xeon AVX-512 Quantized SOTA Suite

Machine: Linux x86_64, 8-core Intel Xeon @ 2.60GHz (AVX-512F/BW/VNNI + GFNI), 15GB RAM.
Protocol: build 8 threads, query 1 thread, full ann-benchmarks datasets (10,000 queries),
recall@10 vs provided exact ground truth. QPS at recall targets is linearly interpolated
along each engine's Pareto frontier (`bench/report.py`).

## nytimes-256-angular  (290,000 vectors, dim=256, k=10, single-thread queries)

| engine | config | build (s) | QPS @ 90% recall | QPS @ 95% recall |
|---|---|---:|---:|---:|
| **zector (FastScan)** | M=24, efC=200 | **50.4** | **6,236** | **2,453** |
| ngt-qg (AVX-512) | edge=100, out=64, in=120, max=96 | 450.1 | 3,694 | 1,693 |
| faiss-hnsw-sq8 + refine | M=24, efC=200, SQ8, k_factor=6 | 35.2 | 1,948 | 502 |
| zector (original baseline) | M=24, efC=200 (pre-FastScan) | 99.4 | 1,880 | 620 |
| faiss-ivfpqfs + refine | nlist=2154, PQ128x4, k_factor=20 | 37.4 | 1,800 | 782 |
| scann | leaves=1615, AQ=0.2 | 17.1 | 851 | 474 |
| usearch (i8) | M=24, efC=200, dtype=i8 | 38.0 | 367 | — (max 90.95%) |
| faiss-ivfrabitqfs + refine | nlist=2154, RaBitQfs, k_factor=6 | 34.0 | — (max 78.27%) | — |

## glove-100-angular  (1,183,514 vectors, dim=100, k=10, single-thread queries)

| engine | config | build (s) | QPS @ 90% recall | QPS @ 95% recall |
|---|---|---:|---:|---:|
| **zector (FastScan)** | M=24, efC=200 | **190.9** | **3,919** | **2,197** |
| faiss-ivfpqfs + refine | nlist=4096, PQ50x4, k_factor=20 | 107.1 | 2,322 | 1,019 |
| scann | leaves=2000, AQ=0.2 | 15.2 | 1,840 | 908 |
| faiss-hnsw-sq8 + refine | M=24, efC=200, SQ8, k_factor=6 | 432.8 | 482 | — (max 91.80%) |
| usearch (i8) | M=24, efC=200, dtype=i8 | 183.4 | — (max 86.78%) | — |
| ngt-qg (AVX-512) | edge=100, out=64, in=120, max=96 | OOM (>15GB)* | — | — |

\* `ngt-qg` ANNG finished in 1,262s (8.0 GB graph file on disk), then OOM'd in `GraphOptimizer` on this 15GB RAM machine.

---

### Full curves — nytimes-256-angular

**zector** (params: `{'m': 24, 'ef_construction': 200, 'turbo': True, 'build_threads': 8}`)
| ef | recall | QPS | avg us | p99 us |
|---:|---:|---:|---:|---:|
| 32 | 87.17% | 8,906 | 105 | 229 |
| 64 | 90.34% | 5,913 | 160 | 369 |
| 96 | 92.31% | 4,760 | 202 | 508 |
| 128 | 93.56% | 3,261 | 294 | 851 |
| 192 | 95.08% | 2,408 | 403 | 1,202 |
| 256 | 95.90% | 1,982 | 493 | 1,431 |
| 384 | 96.71% | 1,146 | 859 | 2,406 |
| 512 | 97.12% | 755 | 1,307 | 3,467 |

**ngt-qg** (params: `{'edge_size': 100, 'outdegree': 64, 'indegree': 120, 'max_edges': 96, 'build_epsilon': 0.02, 'shortcut_reduction': False, 'sample': 4000}`)
| eps | exp | recall | QPS | avg us | p99 us |
|---:|---:|---:|---:|---:|---:|
| -0.02 | 1.5 | 50.89% | 9,964 | 94 | 283 |
| -0.02 | 2.0 | 57.64% | 8,816 | 107 | 209 |
| +0.00 | 1.5 | 69.72% | 7,182 | 131 | 325 |
| +0.00 | 2.0 | 74.23% | 6,561 | 145 | 343 |
| +0.00 | 3.0 | 79.90% | 5,574 | 171 | 320 |
| +0.00 | 5.0 | 85.66% | 3,903 | 246 | 449 |
| +0.02 | 2.0 | 88.36% | 4,331 | 221 | 519 |
| +0.02 | 3.0 | 90.81% | 3,379 | 285 | 599 |
| +0.02 | 5.0 | 92.93% | 2,250 | 431 | 901 |
| +0.04 | 3.0 | 95.72% | 1,499 | 653 | 2,319 |
| +0.04 | 5.0 | 97.08% | 847 | 1,164 | 3,762 |
| +0.06 | 5.0 | 98.28% | 229 | 4,338 | 15,988 |

**faiss-ivfpqfs** (params: `{'mode': 'ivfpqfs', 'nlist': 2154, 'pq_m': 128, 'k_factor': 20.0, 'build_threads': 8}`)
| nprobe | recall | QPS | avg us | p99 us |
|---:|---:|---:|---:|---:|
| 16 | 78.34% | 4,054 | 234 | 358 |
| 32 | 81.34% | 3,875 | 247 | 350 |
| 64 | 84.55% | 2,993 | 322 | 447 |
| 128 | 87.91% | 2,261 | 429 | 602 |
| 192 | 89.75% | 1,859 | 525 | 685 |
| 256 | 91.16% | 1,522 | 642 | 916 |
| 384 | 93.02% | 1,150 | 853 | 1,150 |
| 512 | 94.30% | 879 | 1,119 | 1,561 |
| 768 | 95.90% | 658 | 1,501 | 2,019 |

**faiss-hnsw-sq8** (params: `{'mode': 'hnsw_sq8', 'm': 24, 'ef_construction': 200, 'k_factor': 6.0, 'build_threads': 8}`)
| ef | recall | QPS | avg us | p99 us |
|---:|---:|---:|---:|---:|
| 32 | 83.25% | 4,631 | 207 | 364 |
| 64 | 87.62% | 2,973 | 324 | 542 |
| 96 | 89.53% | 2,160 | 449 | 770 |
| 128 | 90.61% | 1,674 | 582 | 997 |
| 192 | 91.99% | 1,200 | 816 | 1,424 |
| 256 | 92.97% | 1,025 | 958 | 1,380 |
| 384 | 94.29% | 634 | 1,554 | 2,579 |
| 512 | 95.17% | 472 | 2,093 | 3,260 |

**scann** (params: `{'num_leaves': 1615, 'aq_threshold': 0.2}`)
| leaves | recall | QPS | avg us | p99 us |
|---:|---:|---:|---:|---:|
| 20 | 68.85% | 6,983 | 136 | 204 |
| 80 | 78.65% | 2,562 | 378 | 508 |
| 180 | 85.29% | 1,377 | 712 | 999 |
| 260 | 88.47% | 987 | 998 | 1,249 |
| 400 | 91.97% | 677 | 1,462 | 1,856 |
| 600 | 95.06% | 470 | 2,111 | 2,593 |

**usearch** (params: `{'m': 24, 'ef_construction': 200, 'dtype': 'i8', 'build_threads': 8}`)
| ef | recall | QPS | avg us | p99 us |
|---:|---:|---:|---:|---:|
| 32 | 80.09% | 2,620 | 372 | 689 |
| 64 | 84.24% | 1,643 | 598 | 1,071 |
| 128 | 86.89% | 955 | 1,035 | 1,683 |
| 256 | 89.10% | 477 | 2,082 | 3,472 |
| 384 | 90.25% | 337 | 2,953 | 4,512 |
| 512 | 90.95% | 256 | 3,890 | 5,778 |

---

### Full curves — glove-100-angular

**zector** (params: `{'m': 24, 'ef_construction': 200, 'turbo': True, 'build_threads': 8}`)
| ef | recall | QPS | avg us | p99 us |
|---:|---:|---:|---:|---:|
| 32 | 75.24% | 11,503 | 81 | 147 |
| 64 | 80.33% | 7,245 | 130 | 245 |
| 96 | 83.80% | 5,701 | 166 | 343 |
| 128 | 86.41% | 4,910 | 194 | 412 |
| 192 | 90.32% | 3,829 | 252 | 596 |
| 256 | 92.96% | 2,914 | 333 | 890 |
| 384 | 96.27% | 1,749 | 560 | 1,724 |
| 512 | 97.77% | 1,096 | 899 | 2,776 |

**faiss-ivfpqfs** (params: `{'mode': 'ivfpqfs', 'nlist': 4096, 'pq_m': 50, 'k_factor': 20.0, 'build_threads': 8}`)
| nprobe | recall | QPS | avg us | p99 us |
|---:|---:|---:|---:|---:|
| 16 | 74.09% | 5,074 | 186 | 283 |
| 32 | 80.81% | 4,155 | 229 | 358 |
| 64 | 86.24% | 3,502 | 275 | 392 |
| 96 | 88.81% | 2,748 | 352 | 500 |
| 128 | 90.36% | 2,193 | 442 | 606 |
| 192 | 92.22% | 1,834 | 531 | 765 |
| 256 | 93.28% | 1,545 | 632 | 862 |
| 384 | 94.49% | 1,236 | 794 | 1,093 |
| 512 | 95.13% | 962 | 1,022 | 1,394 |
| 768 | 95.80% | 689 | 1,433 | 1,890 |

**scann** (params: `{'num_leaves': 2000, 'aq_threshold': 0.2}`)
| leaves | recall | QPS | avg us | p99 us |
|---:|---:|---:|---:|---:|
| 20 | 75.49% | 6,422 | 146 | 232 |
| 50 | 85.29% | 3,219 | 299 | 421 |
| 80 | 89.07% | 2,037 | 476 | 620 |
| 120 | 91.91% | 1,438 | 680 | 855 |
| 180 | 94.32% | 977 | 1,005 | 1,208 |
| 260 | 96.11% | 794 | 1,244 | 1,516 |
| 400 | 97.81% | 535 | 1,851 | 2,257 |
| 600 | 98.98% | 390 | 2,541 | 3,141 |

**faiss-hnsw-sq8** (params: `{'mode': 'hnsw_sq8', 'm': 24, 'ef_construction': 200, 'k_factor': 6.0, 'build_threads': 8}`)
| ef | recall | QPS | avg us | p99 us |
|---:|---:|---:|---:|---:|
| 16 | 62.37% | 2,854 | 342 | 623 |
| 32 | 72.82% | 1,652 | 592 | 1,061 |
| 64 | 81.09% | 1,094 | 899 | 1,568 |
| 128 | 87.20% | 716 | 1,382 | 2,173 |
| 192 | 90.05% | 477 | 2,074 | 3,348 |
| 256 | 91.80% | 378 | 2,616 | 4,287 |

**usearch** (params: `{'m': 24, 'ef_construction': 200, 'dtype': 'i8', 'build_threads': 8}`)
| ef | recall | QPS | avg us | p99 us |
|---:|---:|---:|---:|---:|
| 16 | 60.55% | 2,575 | 376 | 789 |
| 32 | 70.14% | 2,293 | 426 | 960 |
| 64 | 77.37% | 1,729 | 568 | 1,014 |
| 128 | 82.92% | 907 | 1,090 | 2,164 |
| 256 | 86.78% | 426 | 2,333 | 4,363 |
