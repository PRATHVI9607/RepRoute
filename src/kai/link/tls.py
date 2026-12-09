"""Mutual TLS for the edge-cloud TCP link (ADR 0035). Transport only: frames are unchanged.

File convention in a TLS dir: `ca.crt` plus `<name>.crt` / `<name>.key`, with name `cloud` on the
cloud and `device` on the edge. Stdlib `ssl` only, so the edge install needs nothing extra.
"""

from __future__ import annotations

import asyncio
import ssl
from pathlib import Path

CLOUD_NAME = "cloud"  # the name the cloud certificate must carry; the edge checks it


def _context(purpose: ssl.Purpose, cert: Path, key: Path, ca: Path) -> ssl.SSLContext:
    ctx = ssl.SSLContext(
        ssl.PROTOCOL_TLS_SERVER if purpose is ssl.Purpose.CLIENT_AUTH else ssl.PROTOCOL_TLS_CLIENT
    )
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    ctx.load_cert_chain(cert, key)
    ctx.load_verify_locations(cafile=ca)  # only our private CA is trusted, not the system store
    ctx.verify_mode = ssl.CERT_REQUIRED
    return ctx


def server_context(cert: Path, key: Path, ca: Path) -> ssl.SSLContext:
    """Cloud side: TLS >= 1.3, a client certificate signed by `ca` is mandatory."""
    return _context(ssl.Purpose.CLIENT_AUTH, cert, key, ca)


def client_context(cert: Path, key: Path, ca: Path) -> ssl.SSLContext:
    """Edge side: present `cert`, accept only a server certificate signed by `ca` that is named
    `CLOUD_NAME` (connect with `server_hostname=CLOUD_NAME`; the cloud's LAN IP is not checked).
    Without the name check any device certificate from the same CA could pose as the cloud."""
    ctx = _context(ssl.Purpose.SERVER_AUTH, cert, key, ca)
    ctx.check_hostname = True
    return ctx


def load_dir(tls_dir: Path, name: str) -> tuple[Path, Path, Path]:
    """`(cert, key, ca)` for `name` ("cloud" or "device") in `tls_dir`; missing file is an error."""
    tls_dir = Path(tls_dir)
    paths = (tls_dir / f"{name}.crt", tls_dir / f"{name}.key", tls_dir / "ca.crt")
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(f"TLS file missing: {p}")
    return paths


def peer_name(writer: asyncio.StreamWriter) -> str | None:
    """Subject CN of the peer certificate, or None on plain TCP / no CN."""
    obj = writer.get_extra_info("ssl_object")
    cert = obj.getpeercert() if obj is not None else None
    for rdn in (cert or {}).get("subject", ()):
        for k, v in rdn:
            if k == "commonName":
                return str(v)
    return None
