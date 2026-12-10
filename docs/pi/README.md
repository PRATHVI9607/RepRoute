# Raspberry Pi 4 edge test

The Pi runs the edge runtime (numpy + onnxruntime only, no torch). The laptop runs the cloud
server. Both sit on the same Wi-Fi. Use **HAR or Sleep-EDF only**. SHHS windows, bundles and ids
never leave the laptop (NSRR terms); the scripts refuse them.

Replace `<user>`, `<pi-ip>` and `<laptop-ip>` below. No secrets live in the repo: the Wi-Fi
password and SSH key are set in Raspberry Pi Imager.

## 1. Flash the Pi

1. Install Raspberry Pi Imager on the laptop. Choose device Raspberry Pi 4, OS
   **Raspberry Pi OS Lite (64-bit)**, then the SD card.
2. Open OS customisation (Ctrl+Shift+X or "Edit settings"):
   - hostname `kai-pi`;
   - username `<user>` and a password;
   - Wi-Fi SSID, password, and the Wi-Fi country (the laptop's network, 2.4 or 5 GHz);
   - Services: enable SSH, allow public-key authentication, paste the laptop's `~/.ssh/id_ed25519.pub`
     (`ssh-keygen -t ed25519` first if there is none).
3. Write the card, put it in the Pi, power on. First boot takes about 1-2 minutes.

## 2. Find the Pi and log in

1. `ssh <user>@kai-pi.local` (mDNS). If that fails, find the IP: the router's client list, or
   `ip neigh` on the laptop (Raspberry Pi MACs start b8:27:eb, dc:a6:32, e4:5f:01, d8:3a:dd, 2c:cf:67), or
   `nmap -sn <laptop-subnet>/24`.
2. On the Pi: `uname -m` must print `aarch64`; `python3 --version` is 3.11 or 3.13 (fine, the
   installer fetches its own 3.12). The Pi needs internet for the install (`ping -c1 pypi.org`).
3. Laptop IP for the Pi to reach: `ip -4 route get 1.1.1.1 | sed -n 's/.* src \([0-9.]*\).*/\1/p'`.

## 3. Install (once)

Laptop, repo root:

```bash
scripts/pi/build_edge_wheel.sh <user>@<pi-ip>     # wheel + locked requirements + scripts -> ~/kai-edge
ssh <user>@<pi-ip> 'cd ~/kai-edge && bash install.sh'
```

`install.sh` installs uv, Python 3.12, a venv at `~/kai-edge/venv` with the versions from
`uv.lock` (onnxruntime 1.31.0 has an aarch64 wheel), the kai wheel with `--no-deps`, and checks
that torch/sklearn/pandas/scipy/lightgbm are not imported.

## 4. Export a bundle and start the cloud

Laptop (HAR shown; `sleepedf` works the same, but its window is 30 s, so use `PERIOD_MS`, step 5):

```bash
scripts/pi/export_bundle.sh har <user>@<pi-ip>    # bundle + 100 replay windows + edge.env
KAI_WORK=transfer/har CUDA_VISIBLE_DEVICES= uv run --no-sync kai cloud \
  transfer/har/artifacts/bundles/<bundle-id> --host 0.0.0.0 --port 7400 --allow-plain
```

Without TLS the cloud refuses to listen off loopback unless `--allow-plain` is given: anyone on
the network could then send it frames. Use it on a network you trust, or encrypt the link (below).

The export prints the exact cloud command. If the laptop firewall is on, allow the port:
`sudo ufw allow 7400/tcp` (or firewalld: `sudo firewall-cmd --add-port=7400/tcp`).

### Encrypt the link (mutual TLS, optional, ADR 0035)

Once, on the laptop (keys go to `~/.config/kai/pki`, outside the repo):

```bash
scripts/pi/make_certs.sh ca && scripts/pi/make_certs.sh cloud && scripts/pi/make_certs.sh device pi1
```

`DEVICE=pi1 scripts/pi/export_bundle.sh ... user@pi` then copies the device cert, key (mode 600) and
`ca.crt` to `~/kai-edge/tls/` and prints the cloud command with `--tls-dir ~/.config/kai/pki`.
`run_edge.sh` uses TLS when `~/kai-edge/tls/device.crt` exists (override with `TLS_DIR`), the PING
health check included. Without those files the link stays plain TCP. Certs last 1 year; there is no
revocation list (see the ADR).

## 5. Run on the Pi

```bash
ssh <user>@kai-pi.local
cd ~/kai-edge && ./run_edge.sh
```

It checks the bundle hashes against the manifest, the bundle id against `EXPECT_BUNDLE_ID`, the
replay shape, `vcgencmd get_throttled`, and a PING round trip to the cloud. Then it replays `N`
windows. The log is `~/kai-edge/logs/edge-<time>.log`, telemetry `telemetry-<time>.msgpack`.
Overrides: `N=20 PERIOD_MS=500 ALPHA=0.05 ./run_edge.sh` (`PERIOD_MS` replays faster than real time;
default is the window's real period: HAR 5.12 s, Sleep-EDF 30 s).

## 6. Profile the Pi (H7)

```bash
sudo sh -c 'echo performance | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor'
cd ~/kai-edge && ./profile.sh          # idle Pi; about 1-3 min; pinned to core 3 (PI_CORE=n)
scp <user>@<pi-ip>:kai-edge/profiles/rpi4.json transfer/har/artifacts/profiles/rpi4.json
```

`rpi4.json` has the layout of `local.json` (`profiles`, `overheads`): t_enc_ms median + MAD + q95
per representation, probe/predictor/selector times, and `peak_rss_bytes`. Size, decode, head, load
exponent and `t_io_ms` are copied from the bundle (the Pi cannot measure the cloud side); the file
lists them under `copied_from_bundle`. Load it with `load_profiles(edge_profile=<path>)`.
Report the throttle state printed before and after: a non-zero value invalidates the run.

## 7. Run as a service (optional)

```bash
ssh <user>@<pi-ip> 'cd ~/kai-edge && bash install.sh --service'
journalctl -u kai-edge -f
```

`Restart=on-failure` re-runs after a lost link or a failed check (15 s apart, at most 5 times in
5 minutes). A run that finishes cleanly is not restarted. Stop: `sudo systemctl disable --now kai-edge`.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `cannot reach the cloud at ... after 10 attempts` | cloud not running, wrong `CLOUD_HOST` in `edge.env`, firewall, or Wi-Fi client isolation on the router. From the Pi: `nc -vz <laptop-ip> 7400` |
| latency ~70-90 ms at a 1 s period, but `ping` with `-i 0.01` takes ~3 ms; or the Pi drops Wi-Fi for minutes | Wi-Fi power saving (`iw dev wlan0 get power_save`). Pi, permanent: `printf '[connection]\nwifi.powersave = 2\n' \| sudo tee /etc/NetworkManager/conf.d/90-wifi-powersave-off.conf` and reboot. Laptop cloud on Wi-Fi, until reboot: `sudo iw dev wlan0 set power_save off`. Measured in `experiments/pi/2026-12-10/README.md` |
| `hash mismatch for ...` | the bundle changed after calibration: re-run `export_bundle.sh` |
| `NeedsBundleError: cloud replied NEEDS_BUNDLE` | the cloud serves a different bundle than the edge: start the cloud on the bundle id the export printed |
| `TLS handshake with cloud failed` | the cloud has no `--tls-dir`, the device cert is from another CA, or it expired: re-run `make_certs.sh device <name>` and the export |
| `link to ... lost mid-run` | Wi-Fi drop or cloud stopped. The run is not resumed in place (the cloud's per-connection state is gone): re-run. |
| `invalid EdgeConfig: ...` | a setting in `edge.env` is out of range (alpha in (0,1), period > 0, ...) |
| `vcgencmd get_throttled` not `0x0` | undervoltage or thermal throttle: use the official 5 V 3 A supply, add a heatsink, re-run |
| install fails fetching wheels | the Pi has no internet; check `ping pypi.org`, Wi-Fi country, DNS |
| `ssh: kai-pi.local` not found | use the IP; install avahi on the laptop or read the router client list |
