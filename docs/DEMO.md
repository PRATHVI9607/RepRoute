# Running the demo

Three ways to show Kai, from simplest to most hardware. All use the HAR bundle and its 500
held-out test windows (fold 0). Nothing here is a new measurement for the paper.

```mermaid
flowchart LR
  E[edge: scripts/demo_link.sh edge] -- "frames over TCP :7400<br/>(mutual TLS between laptops)" --> C[cloud: scripts/demo_link.sh cloud]
  C -- "one JSON line per window" --> T[(transfer/har/experiments/live/<br/>cloud-telemetry.jsonl)]
  T --> A[API :8000 /api/live] --> U[UI :5173 Live edge page]
```

## 0. Once per machine

```bash
uv sync --extra lab --extra cpu --all-groups --frozen
cd frontend && npm ci && cd ..
make demo-pack            # stages bundle + 500 windows in dist-pi/demo
```

If `transfer/har/artifacts/bundles/` holds several bundles, pick one: `BUNDLE_ID=<id> make demo-pack`.

## 1. Dashboard only

```bash
make demo                 # API :8000 + UI :5173
```

Open http://localhost:5173. The menu has three groups: **Demo**, **Results**, **Explore**.

## 2. Edge and cloud in two terminals (one laptop)

| terminal | command | shows |
|---|---|---|
| 1 | `make demo` | the dashboard |
| 2 | `make demo-cloud` | one line per window: sender, window, representation, bytes, class, cloud ms |
| 3 | `make demo-edge` | the edge replaying 1 window per second; a summary at the end |

The cloud listens on `127.0.0.1` only. Open **Live edge** in the dashboard to see the same stream.
Faster: `make demo-edge PERIOD_MS=200`.

## 3. Edge and cloud on two laptops

Both laptops on the same network, both with a clone of this repo (step 0 on each, except
`demo-pack`). Laptop A is the cloud, laptop B the edge.

On laptop A:

```bash
scripts/pi/make_certs.sh ca && scripts/pi/make_certs.sh cloud   # once; keys stay in ~/.config/kai/pki
make demo-pack TLS=1      # adds an edge certificate to dist-pi/demo/tls
sudo ufw allow from <laptop B ip> to any port 7400 proto tcp    # if ufw is on
make demo-cloud           # prints this laptop's IP and listens on it with mutual TLS
make demo                 # second terminal: the dashboard
```

Copy `dist-pi/demo/` to laptop B (same path inside its clone), e.g.
`scp -r dist-pi/demo <user>@<laptop B>:<repo>/dist-pi/`. It holds the edge's **private key**:
copy it only to your own machine and delete it after the demo.

On laptop B:

```bash
make demo-edge CLOUD=<laptop A ip>
```

The cloud refuses plain TCP on the network (ADR 0035). College or public Wi-Fi often blocks
traffic between clients; a phone hotspot that both laptops join works.

## 4. Raspberry Pi

See `docs/pi/README.md` (`make pi-up`) and the recorded results in `experiments/pi/2026-12-10/README.md`.

## Tips

- Wi-Fi power saving adds ~70 ms per window when windows are 1 s apart
  (`experiments/pi/2026-12-10/README.md`). For a live show: `sudo iw dev wlan0 set power_save off`
  (until reboot).
- Stop everything with Ctrl+C in each terminal.
