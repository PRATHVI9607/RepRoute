Health: 17 samples over 0.13 h; temperature 30.1-34.5 C; throttled flags 0x0; min available memory 688 MB; edge RSS max 91 MB, slope 2.6 MB/h.

| scenario | representations | median wire bytes | delivered | latency p50 ms | latency p95 ms | deadline misses |
|---|---|---|---|---|---|---|
| telemetry-20261210-071300.msgpack | r0_raw 26, r2a_wavelet 10, r2b_wavelet 27, r3_spectral 4, r4_summary 3, r6_bottleneck 27, r7_vq 3 | 152.0 | 100/100 | 70.8 | 425.8 | 7 |

Latency drift, median of first vs last 100 delivered windows (ms):
- telemetry-20261210-071300.msgpack: - -> -
