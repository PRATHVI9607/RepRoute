Health: 17 samples over 0.13 h; temperature 30.1-33.6 C; throttled flags 0x0; min available memory 689 MB; edge RSS max 92 MB, slope 11.1 MB/h.

| scenario | representations | median wire bytes | delivered | latency p50 ms | latency p95 ms | deadline misses |
|---|---|---|---|---|---|---|
| telemetry-tls-soak.msgpack | r0_raw 176, r2a_wavelet 69, r2b_wavelet 75, r3_spectral 15, r4_summary 26, r6_bottleneck 129, r7_vq 10 | 174.0 | 500/500 | 13.2 | 26.8 | 10 |

Latency drift, median of first vs last 100 delivered windows (ms):
- telemetry-tls-soak.msgpack: 13.2 -> 13.8
