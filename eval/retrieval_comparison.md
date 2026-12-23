# Retrieval Strategy Comparison (`top_k=3`, `N=16`)

| Strategy | Accuracy | Recall@K | Abstention Accuracy | Mean Retrieval (ms) | P95 Retrieval (ms) | Mean Tokens Sent |
|---|---:|---:|---:|---:|---:|---:|
| `dense` | 100.0% | 100.0% | 100.0% | 489.2 | 627.6 | 559 |
| `bm25` | 93.8% | 100.0% | 100.0% | 0.3 | 0.5 | 598 |
| `hybrid` | 75.0% | 100.0% | 100.0% | 454.0 | 576.3 | 437 |
