# Operations and readiness tests

Setup is in [README.md](README.md). This page covers running the cloud as a service and the
three readiness tests. All results are exploratory (one run each); reports go to `experiments/`.
Every script passes `TLS_DIR` through when it is set (mutual TLS) and works without it.

## Cloud as a user service (laptop)

```bash
DS=har BUNDLE_ID=12f4c8d563b9 [PORT=7400] TLS_DIR=/abs/certs deploy/install-cloud-service.sh  # or PLAIN=1
systemctl --user start kai-cloud        # journalctl --user -u kai-cloud -f
loginctl enable-linger "$USER"          # optional: keep it running after logout
```

`install-cloud-service.sh` renders `deploy/kai-cloud.service` into `~/.config/systemd/user/` and
runs `daemon-reload`; it does not start it. `BUNDLE_ID` can be left out when the dataset has one
bundle. The unit runs on CPU (`CUDA_VISIBLE_DEVICES=`), `Restart=on-failure`, 5 s apart. Cloud
decisions go to `transfer/<DS>/experiments/live/cloud-telemetry.jsonl`.
Remove: `systemctl --user disable --now kai-cloud && rm ~/.config/systemd/user/kai-cloud.service`.

## One-command up/down/status

```bash
make pi-up [DS=har] [PI=user@host]     # install + start cloud service, then start kai-edge on the Pi
make pi-status                         # cloud state, Pi state, last 5 Pi journal lines, temp, throttle
make pi-logs                           # follow both journals
make pi-down                           # stop the Pi service, then the cloud service
```

`pi-up` and `pi-down` need passwordless `sudo systemctl` on the Pi. Throttle `0x0` is healthy.

## Fault test: `scripts/pi/fault_test.sh [a b c d]`

Run on the laptop with no other measurement active; it restarts the Pi service. Env: `PI`, `DS`,
`X` (resume budget, default 90 s), `DOWN_S` (10), `WIFI_OFF_S` (20), `TLS_DIR`.
"Resumed" means the cloud telemetry file gains new lines. Report: `experiments/pi/<date>/fault-report.md`.

| Scenario | What happens | PASS means | Undo |
|---|---|---|---|
| a | cloud stopped `DOWN_S` s, then started | the Pi journal shows `EdgeLinkError`, the service restarts, new decisions within `X` s of cloud start | script starts the cloud again (also on exit) |
| b | Pi Wi-Fi off `WIFI_OFF_S` s | the Pi is reachable again and decisions resume within `X` s | a timer on the Pi (`kai-wifi-guard`) runs `nmcli radio wifi on` after `WIFI_OFF_S`+5 s, armed and checked before Wi-Fi goes off; the trap also tries. By hand: power-cycle the Pi, or `nmcli radio wifi on` on its console |
| c | `sudo systemctl reboot` mid-run | Pi reachable after boot and the enabled service streams within `X` s | a reboot undoes itself; needs `systemctl enable kai-edge` (`install.sh --service`) |
| d | edge started, cloud started `DOWN_S` s later | the edge connects with backoff (total about 47 s) and decisions arrive within `X` s | cloud is started by the script |

Exit code 1 if any scenario FAILs. On exit the script restores: cloud running, Wi-Fi on, `kai-edge`
in the state it had at the start. Note `StartLimitBurst=5` per 300 s on the Pi: the script runs
`reset-failed` before each stream, but do not loop it.

## Link shaping: `scripts/pi/shape.sh`

```bash
make pi-down        # the service must be stopped (or FORCE=1)
PI=user@host N=100 PERIOD_MS=500 scripts/pi/shape.sh
```

Rates `64kbit 256kbit 1mbit 4mbit` (tbf) and `bursty` (netem: delay 40 +-20 ms, Gilbert-Elliott
loss, 1 mbit) are applied on the Pi's `wlan0` egress, only for traffic to the cloud port, so ssh
stays responsive. Each run calls `run_edge.sh`; the telemetry is fetched and summarised by
`scripts/pi/summarise_telemetry.py` (representation histogram, median wire bytes, delivered,
latency p50/p95, deadline misses; a miss is an undelivered or late window). Report:
`experiments/pi/<date>/shaping-report.md`, raw files in `shaping/`. About 5 x (N x PERIOD_MS) s.

PASS has no threshold: the report is the result. Sanity: lower rates should shift the histogram to
smaller representations, with delivered at or near N. A failed run is a row, not an abort.

Undo (three layers): the script's EXIT/INT/TERM trap, a timer on the Pi (`kai-shape-guard`)
that deletes the qdisc after the run budget, and by hand:
`ssh <pi> 'sudo tc qdisc del dev wlan0 root'`.

## Load test: `uv run --no-sync python scripts/load_test.py`

Starts one cloud on loopback (ephemeral port, never 7400) and K edges in one process for
K = 1, 2, 4, 8, 16, 32 (`--quick`: K up to 4, 20 windows each, a few seconds; `--ks`, `--windows`,
`--period-ms` override). Output `experiments/load/<date>/load.json` and `load.md`: windows/s,
delivered %, latency p50/p95/p99, cloud CPU % (of one core) and peak RSS. Exit 1 if any edge
raised. The full run uses 100 windows per edge at a 20 ms period and loads the laptop: not during
a latency measurement. At large K the edges share one Python process, so a plateau can be the
edge side. Nothing to undo; the cloud subprocess is terminated on exit.

## Not covered

No shellcheck was available when these were written; `bash -n` only. Scenarios b to d and
`shape.sh` were not run against a Pi when written.
