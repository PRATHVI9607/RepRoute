# Raspberry Pi 4 edge test, 2026-12-09 (exploratory)

First run of the Pi kit (`docs/pi/README.md`) on real hardware. Not part of the pre-registered
experiments; no hypothesis verdict changes. Every number below is copied from the logs in this
folder.

Setup: Raspberry Pi 4 Model B Rev 1.5 (1 GB), Raspberry Pi OS Trixie Lite arm64, kernel
6.18.65+rpt-rpi-v8, Python 3.12.16, onnxruntime 1.31.0, bootloader 2026-11-17. Cloud on the laptop
over home Wi-Fi (Pi on 2.4 GHz, laptop on 5 GHz, same router). Governor `performance`;
`throttled=0x0` before and after every run.

| run | file | windows | delivered | replay period | latency median / MAD / max (ms) |
|---|---|---|---|---|---|
| HAR, bundle 12f4c8d563b9 | `run-har.log` | 100 | 100 | 500 ms (real: 5.12 s) | 78.4 / 28.1 / 178.7 |
| Sleep-EDF, bundle e13ec33c6c73 | `run-sleepedf.log` | 100 | 100 | 500 ms (real: 30 s) | 80.5 / 25.5 / 156.5 |

Cloud PING round trip before the runs: 1.85 ms (HAR) and 1.66 ms (Sleep-EDF).

Encode time on the Pi (`profile-har.log`, core 3, 60 repeats, median ms): r0_raw 0.008,
r1_lossless 0.105, r2a_wavelet 1.031, r2b_wavelet 0.991, r3_spectral 0.508, r4_summary 0.297,
r5_ae 0.342, r6_bottleneck 0.332, r7_vq 0.338. Probe 0.295, predictor 0.121, selector 0.144.
Peak RSS of the profiling process 90968064 bytes. `rpi4-har.json` is the profile in the
`local.json` layout; size, decode, head and `t_io_ms` are copied from the bundle.

Telemetry (`telemetry-*.msgpack`, one record per window) holds the representation chosen per
window and its wire bytes. The latency includes the Wi-Fi hop and the laptop's cloud head.
