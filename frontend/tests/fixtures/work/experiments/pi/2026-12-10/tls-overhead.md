# Plain TCP vs mutual TLS on the Pi (2026-12-10, exploratory)

| scenario | representations | median wire bytes | delivered | latency p50 ms | latency p95 ms | deadline misses |
|---|---|---|---|---|---|---|
| plain run 1 | r0_raw 26, r2a_wavelet 10, r2b_wavelet 27, r3_spectral 4, r4_summary 3, r6_bottleneck 27, r7_vq 3 | 152.0 | 100/100 | 74.1 | 129.8 | 0 |
| tls run 1 | r0_raw 26, r2a_wavelet 10, r2b_wavelet 27, r3_spectral 4, r4_summary 3, r6_bottleneck 27, r7_vq 3 | 152.0 | 100/100 | 74.7 | 143.6 | 0 |
| plain run 2 | r0_raw 26, r2a_wavelet 10, r2b_wavelet 27, r3_spectral 4, r4_summary 3, r6_bottleneck 27, r7_vq 3 | 152.0 | 100/100 | 80.0 | 141.4 | 1 |
| tls run 2 | r0_raw 26, r2a_wavelet 10, r2b_wavelet 27, r3_spectral 4, r4_summary 3, r6_bottleneck 27, r7_vq 3 | 152.0 | 100/100 | 79.3 | 149.3 | 0 |
