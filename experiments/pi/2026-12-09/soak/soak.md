Health: 256 samples over 2.13 h; temperature 30.1-40.4 C; throttled flags 0x0; min available memory 686 MB; edge RSS max 90 MB, slope 0.1 MB/h.

| scenario | representations | median wire bytes | delivered | latency p50 ms | latency p95 ms | deadline misses |
|---|---|---|---|---|---|---|
| telemetry-20261209-220752.msgpack | r0_raw 176, r2a_wavelet 69, r2b_wavelet 75, r3_spectral 15, r4_summary 26, r6_bottleneck 129, r7_vq 10 | 174.0 | 500/500 | 124.2 | 415183.5 | 113 |
| telemetry-20261209-225031.msgpack | r0_raw 176, r2a_wavelet 69, r2b_wavelet 75, r3_spectral 15, r4_summary 26, r6_bottleneck 129, r7_vq 10 | 174.0 | 500/500 | 67.8 | 177.0 | 23 |
| telemetry-20261209-233309.msgpack | r0_raw 176, r2a_wavelet 69, r2b_wavelet 75, r3_spectral 15, r4_summary 26, r6_bottleneck 129, r7_vq 10 | 174.0 | 500/500 | 100.3 | 202.5 | 8 |

Latency drift, median of first vs last 100 delivered windows (ms):
- telemetry-20261209-220752.msgpack: 86.4 -> 75.8
- telemetry-20261209-225031.msgpack: 63.3 -> 61.0
- telemetry-20261209-233309.msgpack: 89.0 -> 100.0
