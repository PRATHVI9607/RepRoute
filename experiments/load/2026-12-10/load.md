# Cloud load test (2026-12-10)

HAR bundle 12f4c8d563b9, 100 windows per edge, period 20.0 ms, loopback, 12 logical CPUs. Edges share one Python process, so large K is partly an edge-side limit. CPU % is of one core. Exploratory.

| K | windows/s | delivered % | p50 ms | p95 ms | p99 ms | cloud CPU % | cloud RSS MB | edge errors |
|---|---|---|---|---|---|---|---|---|
| 1 | 50.1 | 100.0 | 1.2 | 1.8 | 1.9 | 1.0 | 254.5 | 0 |
| 2 | 100.3 | 100.0 | 1.8 | 3.0 | 3.4 | 3.0 | 254.6 | 0 |
| 4 | 200.6 | 100.0 | 1.3 | 2.8 | 3.2 | 3.0 | 254.7 | 0 |
| 8 | 400.7 | 100.0 | 1.0 | 3.0 | 4.3 | 5.0 | 254.9 | 0 |
| 16 | 800.1 | 100.0 | 0.7 | 1.7 | 2.8 | 8.5 | 256.4 | 0 |
| 32 | 1593.2 | 100.0 | 0.6 | 1.7 | 9.9 | 15.4 | 257.0 | 0 |
