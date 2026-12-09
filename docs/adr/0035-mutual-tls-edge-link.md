# ADR 0035 — Mutual TLS on the edge-cloud link

Date: 2026-12-09. Status: accepted. No pre-registered policy, threshold, verdict or number changes:
this is transport only and the frame format in `kai.contracts` is untouched.

## Context

The edge-to-cloud link was plain TCP. Anyone on the LAN could read the sensor payloads, inject
frames into a cloud, or answer an edge with forged replies.

## Decision

1. **mTLS.** The cloud and each edge device present a certificate signed by one private CA
   (ECDSA P-256, CA 5 years, leaf 1 year, made by `scripts/pi/make_certs.sh` into
   `${KAI_PKI:-~/.config/kai/pki}`, outside the repo). TLS 1.3 minimum, client certificate
   required, only our CA is trusted (not the system store).
2. **One certificate per device**, so a device is named by its subject CN. The cloud logs that CN
   as `peer` in its telemetry JSONL (with `t_unix` and `payload_bytes`; plain TCP logs `ip:port`).
3. **Transport only.** `kai.link.tls` (stdlib `ssl`) builds the contexts; `asyncio.start_server` and
   `open_connection` take them. Frames, `contracts/` and the cloud logic do not change. TLS is on
   only when `--tls-dir` is given (`kai cloud`, `kai edge`) or `~/kai-edge/tls/device.crt` exists
   (Pi scripts); otherwise plain TCP, as before. Without TLS the cloud refuses to listen off
   loopback unless `--allow-plain` is given (`PLAIN=1` for the service), and an edge given a
   `--tls-dir` without its device files stops instead of falling back to plain TCP.
4. **File convention** in a TLS dir: `ca.crt`, `cloud.crt`/`cloud.key` (cloud), `device.crt`/
   `device.key` (edge). `export_bundle.sh` copies the chosen device cert as `device.*`.
5. **Name check, not IP check.** The cloud is reached by LAN IP, which no certificate names, so the edge connects with `server_hostname="cloud"` and the cloud certificate must carry `DNS:cloud`. Leaf certificates carry an extended key usage: `serverAuth` for the cloud, `clientAuth` for devices. Without both, any device certificate from the same CA could pose as the cloud (review finding, 2026-12-09; `test_device_cert_cannot_pose_as_the_cloud`, `test_cloud_cert_with_another_name_is_rejected`).
6. **Fail fast.** TLS 1.3 shows a refused client certificate only on the first read, so
   `connect_with_backoff` does one PING round trip after the handshake. A handshake or
   certificate failure raises `EdgeLinkError("TLS handshake with cloud failed: ...")` at once and is
   not retried; unreachable-host errors, resets (a cloud restarting) and a PING that gets no
   reply within `timeout_s` (10 s) back off as before. The cloud sets TCP keepalive (30 s idle,
   3 probes 10 s apart), so a peer that vanished frees its connection.

## Consequences

- One handshake per connection; the per-frame encryption cost on the Pi is not measured yet
  (to measure before any latency claim about the TLS link).
- Cert rotation is manual: re-run `make_certs.sh device <name>` and `export_bundle.sh` before the
  leaf expires. Expiry stops the device at the handshake.
- Revocation is coarse. There is no CRL or OCSP and no allowlist in the cloud. To cut off a device,
  re-issue a new CA and every cert (or stop trusting it by replacing `ca.crt` on the cloud).
  A per-device allowlist on the CN is not built.
- Not handled: a stolen device key (valid until expiry), traffic analysis (frame sizes and timing
  are visible), a compromised CA key, and the backend/frontend/demo HTTP surfaces.
- The `kai.edge` import rule holds: only the stdlib is added.
