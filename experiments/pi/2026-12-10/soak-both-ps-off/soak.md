Health: 86 samples over 0.71 h; temperature 29.7-33.6 C; throttled flags 0x0; min available memory 687 MB; edge RSS max 92 MB, slope 2.2 MB/h.

| scenario | representations | median wire bytes | delivered | latency p50 ms | latency p95 ms | deadline misses |
|---|---|---|---|---|---|---|
| telemetry-20261210-083404.msgpack | r0_raw 176, r2a_wavelet 69, r2b_wavelet 75, r3_spectral 15, r4_summary 26, r6_bottleneck 129, r7_vq 10 | 174.0 | 500/500 | 17.0 | 23.5 | 2 |

Latency drift, median of first vs last 100 delivered windows (ms):
- telemetry-20261210-083404.msgpack: 17.6 -> 17.0
