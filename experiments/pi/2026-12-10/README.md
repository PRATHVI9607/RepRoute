# Raspberry Pi 4 product-readiness tests, 2026-12-09/10 (exploratory)

Same Pi and laptop as `../2026-12-09/README.md`. All runs are exploratory: none is pre-registered,
and no hypothesis verdict changes. Every number below is copied from the files named in the same
row. Code at commit 3efc2ea plus `scripts/pi/product_tests.sh`, `scripts/pi/soak_report.py` and the
`e7_pi.py` clean-up (this commit). Edge to cloud over mutual TLS (ADR 0035) unless a row says plain.
HAR bundle 12f4c8d563b9 unless a row says otherwise; `e7_pi.py` builds bundle d1a59c33c002 with the
Pi's edge times (`KAI_PROFILE=rpi4`).

## Wi-Fi power saving: what it did to the results

Both machines started with Wi-Fi power saving on (the OS defaults). It explains two effects.

1. **Pi side: drops.** In the 2.1 h soak (`../2026-12-09/soak/`) the Pi's Wi-Fi disconnected itself
   three times (`CTRL-EVENT-DISCONNECTED ... locally_generated=1` at 22:05:47, 22:13:58 and 22:21:57,
   signal -42 dBm). The second outage lasted 8 min: windows 70-175 of run 1 waited and were
   delivered up to 542.9 s late (counted as deadline misses, none lost). These lines were read from
   the Pi's journal during the session; the journal is kept in memory only and was lost at the next
   reboot, so no log file is in this folder. After `wifi.powersave = 2`
   (`/etc/NetworkManager/conf.d/90-wifi-powersave-off.conf` on the Pi) both later soaks logged 0
   disconnects (`soak-*/wifi-disconnects.txt`). Two short runs, not proof that drops are gone.
2. **Laptop side: latency.** With one window per second, pings from the Pi to the laptop averaged
   72.8 ms (packets 10 ms apart: 3.0 ms). After `iw dev wlan0 set power_save off` on the laptop
   (for this session only) the 1 s ping averaged 5.4 ms. Turning off the Pi's power saving alone did
   not change the latency (`soak-powersave-off/`, `e7-powersave-off/`).

A deployed cloud would sit on a wired link; the rows marked "both off" are the closest to that.

## Results

| test | power saving | result | files |
|---|---|---|---|
| soak, 3 × 500 HAR windows at the real 5.12 s period, 2.13 h | both on | 500/500 delivered each run; p50 124.2 / 67.8 / 100.3 ms; deadline misses 113 / 23 / 8; 30.1-40.4 °C, throttled 0x0, min 686 MB free, edge RSS max 90 MB, slope 0.1 MB/h | `../2026-12-09/soak/soak.md` |
| plain TCP vs mutual TLS, 2 × 100 windows each, interleaved | both on | p50 plain 74.1 / 80.0 ms, TLS 74.7 / 79.3 ms; all delivered | `tls-overhead.md` |
| faults: cloud killed 10 s, Pi Wi-Fi off 20 s, Pi reboot, cloud started after the edge | both on | all PASS; stream resumed after 22.1 / 34.6 / 51.0 / 19.1 s (budget 90 s) | `fault-report.md` |
| egress shaping on the Pi: 64k, 256k, 1M, 4M bit/s, bursty lossy | both on | 100/100 delivered at every rate; p50 75.9-80.6 ms, bursty 113.2 ms; same representations at every rate (a HAR window is ~152 B, so even 64 kbit/s is not tight) | `shaping-report.md` |
| cloud load, K = 1-32 simulated edges on loopback | n/a | 100 % delivered, no edge errors; K = 32: 1593.2 windows/s, p95 1.7 ms, cloud 15.4 % of one core, RSS 257.0 MB | `../../load/2026-12-10/load.md` |
| TLS run, 100 windows at 1 s | Pi off, laptop on | 100/100; p50 69.0 ms | `run-0710-laptop-ps-on/` |
| soak, 100 windows at 5.12 s | Pi off, laptop on | 100/100; p50 70.8 ms, 7 misses; 0 disconnects | `soak-powersave-off/` |
| TLS run, 500 windows at 1 s; Live page check | both off | 500/500; p50 13.2 ms, p95 26.8 ms, 10 misses; `/api/live` saw peer `fuyutsuki` streaming | `tls-run-both-ps-off/` |
| soak, 500 windows at 5.12 s, 0.71 h | both off | 500/500; p50 17.0 ms, p95 23.5 ms, 2 misses; 29.7-33.6 °C, 0x0, min 687 MB free; 0 disconnects | `soak-both-ps-off/` |

The replay holds the 500 test windows of fold 0, so runs asked for more windows stop at 500.

## Simulator vs Pi (H7 rule on the Pi, exploratory)

E7's rule: H7 passes when the largest p50 relative gap is at most 0.10 and selection agreement is at
least 0.85. 300 windows per rate, 1000 ms period, DES given the Pi's measured median PING RTT.

| run | files | max p50 gap | min agreement | p50 real / sim ms at 256k, 1M, 5M | H7 |
|---|---|---|---|---|---|
| both on | `e7-pi.json` | 0.896 | 1.0 | 87.6/14.5, 88.4/9.8, 79.4/8.3 | fail |
| Pi off, laptop on | `e7-powersave-off/` | 0.885 | 1.0 | 88.0/13.7, 84.7/9.7, 51.6/36.8 | fail |
| both off | `e7-both-ps-off/` | 0.323 | 1.0 | 19.9/13.8, 14.3/9.7, 11.7/8.1 | fail |

The edge chose the same representation as the simulator for every window in all three runs. Latency
fails the 10 % rule in all three. The first run stays the result of record; the later two are
re-measurements after a cause was found, not replacements. With both power savings off, the
remaining gap is 3.6-6.1 ms per window, which the DES (given one median RTT and no Wi-Fi jitter)
does not model. In the 5 Mbit/s row of the second run the measured RTT was 58.91 ms (one slow PING
burst), which is why its simulated p50 is 36.8 ms.

## Not covered

- One Pi, one home network, one dataset (HAR) for every test except the earlier Sleep-EDF run.
- Short runs: 0.71 h is the longest run with power saving off.
- The laptop power-saving change is not persistent; it is back on after a reboot or Wi-Fi reconnect.
