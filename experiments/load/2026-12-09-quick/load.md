# Cloud load test (2026-12-09)

HAR bundle 12f4c8d563b9, 20 windows per edge, period 20.0 ms, loopback, 12 logical CPUs. Edges share one Python process, so large K is partly an edge-side limit. CPU % is of one core. Exploratory.

| K | windows/s | delivered % | p50 ms | p95 ms | p99 ms | cloud CPU % | cloud RSS MB | edge errors |
|---|---|---|---|---|---|---|---|---|
| 1 | 50.1 | 100.0 | 1.8 | 2.9 | 3.2 | 0.0 | 254.4 | 0 |
| 2 | 101.5 | 100.0 | 2.1 | 3.7 | 3.9 | 5.1 | 254.8 | 0 |
| 4 | 202.3 | 100.0 | 1.7 | 3.4 | 4.0 | 2.5 | 254.8 | 0 |
