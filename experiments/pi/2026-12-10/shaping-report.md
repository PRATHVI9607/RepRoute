# Link shaping on the Pi (2026-12-10)

Pi `<user>@<pi>`, interface `wlan0`, egress to cloud port 7400, N=100, period 500 ms, bundle 12f4c8d563b9.
Rates use tbf (burst 6000 B, latency 300 ms); `bursty` is netem: 40 ms +-20 ms delay, Gilbert-Elliott
loss (1% to bad, 10% back, 70% loss in bad, 0.1% in good), rate 1 mbit. Exploratory, one run each.

| scenario | representations | median wire bytes | delivered | latency p50 ms | latency p95 ms | deadline misses |
|---|---|---|---|---|---|---|
| 64kbit | r0_raw 26, r2a_wavelet 10, r2b_wavelet 27, r3_spectral 4, r4_summary 3, r6_bottleneck 27, r7_vq 3 | 152.0 | 100/100 | 80.1 | 154.8 | 1 |
| 256kbit | r0_raw 26, r2a_wavelet 10, r2b_wavelet 27, r3_spectral 4, r4_summary 3, r6_bottleneck 27, r7_vq 3 | 152.0 | 100/100 | 80.6 | 127.6 | 0 |
| 1mbit | r0_raw 26, r2a_wavelet 10, r2b_wavelet 27, r3_spectral 4, r4_summary 3, r6_bottleneck 27, r7_vq 3 | 152.0 | 100/100 | 77.8 | 149.0 | 0 |
| 4mbit | r0_raw 26, r2a_wavelet 10, r2b_wavelet 27, r3_spectral 4, r4_summary 3, r6_bottleneck 27, r7_vq 3 | 152.0 | 100/100 | 75.9 | 205.0 | 1 |
| bursty | r0_raw 26, r2a_wavelet 10, r2b_wavelet 27, r3_spectral 4, r4_summary 3, r6_bottleneck 27, r7_vq 3 | 152.0 | 100/100 | 113.2 | 202.6 | 2 |
