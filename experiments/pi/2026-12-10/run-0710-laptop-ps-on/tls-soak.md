Health: 4 samples over 0.03 h; temperature 30.6-32.6 C; throttled flags 0x0; min available memory 680 MB; edge RSS max 91 MB, slope -0.0 MB/h.

| scenario | representations | median wire bytes | delivered | latency p50 ms | latency p95 ms | deadline misses |
|---|---|---|---|---|---|---|
| telemetry-tls-soak.msgpack | r0_raw 26, r2a_wavelet 10, r2b_wavelet 27, r3_spectral 4, r4_summary 3, r6_bottleneck 27, r7_vq 3 | 152.0 | 100/100 | 69.0 | 126.8 | 0 |

Latency drift, median of first vs last 100 delivered windows (ms):
- telemetry-tls-soak.msgpack: - -> -
