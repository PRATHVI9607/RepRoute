"""Mutual TLS on the edge link (ADR 0035): who gets in, and that rejection is not retried."""

from __future__ import annotations

import asyncio
import shutil
import ssl
import subprocess
import time
from pathlib import Path

import pytest

from kai.cloud.server import CloudServer
from kai.contracts import frame as fr
from kai.edge.runtime import EdgeLinkError, connect_with_backoff
from kai.link.framing import DECISION_CODE, PING_CODE, read_reply
from kai.link.tls import client_context, load_dir, peer_name, server_context

pytestmark = pytest.mark.skipif(shutil.which("openssl") is None, reason="needs the openssl CLI")


def _sh(*args: str, cwd: Path) -> None:
    subprocess.run(["openssl", *args], cwd=cwd, check=True, capture_output=True)


def make_pki(d: Path, ca: str = "ca", leaves: tuple[str, ...] = ("cloud", "device")) -> None:
    d.mkdir(parents=True, exist_ok=True)
    _sh("ecparam", "-name", "prime256v1", "-genkey", "-noout", "-out", f"{ca}.key", cwd=d)
    _sh("req", "-x509", "-new", "-key", f"{ca}.key", "-subj", f"/CN=kai-{ca}", "-days", "2",
        "-out", f"{ca}.crt", cwd=d)  # fmt: skip
    for n in leaves:
        _sh("ecparam", "-name", "prime256v1", "-genkey", "-noout", "-out", f"{n}.key", cwd=d)
        _sh("req", "-new", "-key", f"{n}.key", "-subj", f"/CN={n}", "-out", f"{n}.csr", cwd=d)
        eku = "serverAuth" if n.startswith("cloud") else "clientAuth"  # as make_certs.sh
        san = "cloud" if n.startswith("cloud") else n
        (d / "ext.cnf").write_text(
            f"keyUsage=critical,digitalSignature\nextendedKeyUsage={eku}\nsubjectAltName=DNS:{san}\n"
        )
        _sh("x509", "-req", "-in", f"{n}.csr", "-CA", f"{ca}.crt", "-CAkey", f"{ca}.key",
            "-CAcreateserial", "-days", "2", "-extfile", "ext.cnf",
            "-out", f"{n}.crt", cwd=d)  # fmt: skip


@pytest.fixture(scope="module")
def pki(tmp_path_factory):
    good = tmp_path_factory.mktemp("pki")
    make_pki(good)
    rogue = tmp_path_factory.mktemp("rogue")
    make_pki(rogue, leaves=("device",))  # a device cert from another CA
    return good, rogue


PING = fr.pack(fr.Frame(PING_CODE, b"\0\0\0\0", 0, 0, b""))


def with_server(server: CloudServer, d: Path, body):
    async def main():
        ctx = server_context(*load_dir(d, "cloud"))
        srv = await asyncio.start_server(server.serve_client, "127.0.0.1", 0, ssl=ctx)
        port = srv.sockets[0].getsockname()[1]
        try:
            return await body(port)
        finally:
            srv.close()
            await srv.wait_closed()

    return asyncio.run(main())


def test_valid_client_ping_and_telemetry(pki) -> None:
    good, _ = pki
    seen: list = []
    server = CloudServer(None, on_record=lambda *a: seen.append(a))  # type: ignore[arg-type]

    async def body(port):
        cctx = client_context(*load_dir(good, "device"))
        reader, writer = await connect_with_backoff("127.0.0.1", port, 1, ssl=cctx)
        writer.write(PING)
        await writer.drain()
        assert (await read_reply(reader)).status == "PONG"
        writer.write(fr.pack(fr.Frame(DECISION_CODE, b"\0\0\0\0", 1, 0, b"\x02")))
        await writer.drain()
        assert (await read_reply(reader)).status == "OK"
        writer.close()
        await asyncio.sleep(0.05)

    with_server(server, good, body)
    (event, payload_bytes, peer), *_ = seen
    assert event[0] == 1
    assert payload_bytes == 1
    assert peer == "device"


def _rejected(good: Path, make_ctx) -> float:
    async def body(port):
        t0 = time.monotonic()
        with pytest.raises(EdgeLinkError, match="TLS handshake with cloud failed"):
            await connect_with_backoff("127.0.0.1", port, 10, base_s=1.0, ssl=make_ctx())
        return time.monotonic() - t0

    return with_server(CloudServer(None), good, body)  # type: ignore[arg-type]


def test_client_without_cert_rejected_fast(pki) -> None:
    good, _ = pki

    def ctx():
        c = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        c.minimum_version = ssl.TLSVersion.TLSv1_3
        c.check_hostname = False
        c.load_verify_locations(cafile=good / "ca.crt")
        return c

    assert _rejected(good, ctx) < 3


def test_client_cert_from_other_ca_rejected_fast(pki) -> None:
    good, rogue = pki
    cert, key, _ = load_dir(rogue, "device")
    assert _rejected(good, lambda: client_context(cert, key, good / "ca.crt")) < 3


def test_plain_tcp_client_rejected(pki) -> None:
    good, _ = pki

    async def body(port):
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        writer.write(PING)
        await writer.drain()
        with pytest.raises((asyncio.IncompleteReadError, ConnectionError)):
            await read_reply(reader)
        writer.close()

    with_server(CloudServer(None), good, body)  # type: ignore[arg-type]


def test_peer_name_none_on_plain_tcp() -> None:
    class W:
        def get_extra_info(self, _k):
            return None

    assert peer_name(W()) is None  # type: ignore[arg-type]


def _server_with(d: Path, cert: str, body):
    """A server presenting `<cert>.crt` from `d` (signed by the good CA)."""

    async def main():
        ctx = server_context(d / f"{cert}.crt", d / f"{cert}.key", d / "ca.crt")
        srv = await asyncio.start_server(CloudServer(None).serve_client, "127.0.0.1", 0, ssl=ctx)  # type: ignore[arg-type]
        try:
            return await body(srv.sockets[0].getsockname()[1])
        finally:
            srv.close()
            await srv.wait_closed()

    return asyncio.run(main())


def test_device_cert_cannot_pose_as_the_cloud(tmp_path) -> None:
    """A stolen device certificate (same CA, clientAuth only) must not pass as the cloud."""
    d = tmp_path / "pki"
    make_pki(d, leaves=("cloud", "device", "intruder"))
    cctx = client_context(*load_dir(d, "device"))

    async def body(port):
        with pytest.raises(EdgeLinkError, match="TLS handshake with cloud failed"):
            await connect_with_backoff("127.0.0.1", port, 3, base_s=0.1, ssl=cctx)

    _server_with(d, "intruder", body)


def test_cloud_cert_with_another_name_is_rejected(tmp_path) -> None:
    """Right CA and serverAuth, but not named `cloud`: the edge refuses it."""
    d = tmp_path / "pki"
    make_pki(d, leaves=("cloud2", "device"))
    # make_pki names every cloud* cert `cloud`: re-issue cloud2 under its own name
    (d / "ext.cnf").write_text(
        "keyUsage=critical,digitalSignature\nextendedKeyUsage=serverAuth\nsubjectAltName=DNS:cloud2\n"
    )
    _sh("req", "-new", "-key", "cloud2.key", "-subj", "/CN=cloud2", "-out", "c2.csr", cwd=d)
    _sh("x509", "-req", "-in", "c2.csr", "-CA", "ca.crt", "-CAkey", "ca.key", "-CAcreateserial",
        "-days", "2", "-extfile", "ext.cnf", "-out", "cloud2.crt", cwd=d)  # fmt: skip
    cctx = client_context(*load_dir(d, "device"))

    async def body(port):
        with pytest.raises(EdgeLinkError, match="TLS handshake with cloud failed"):
            await connect_with_backoff("127.0.0.1", port, 3, base_s=0.1, ssl=cctx)

    _server_with(d, "cloud2", body)


def test_silent_cloud_after_handshake_times_out_and_retries(pki) -> None:
    """Wi-Fi drop right after the handshake: the PING times out and is retried, not hung on."""
    good, _ = pki

    async def silent(reader, writer):
        await asyncio.sleep(30)

    async def main():
        ctx = server_context(*load_dir(good, "cloud"))
        srv = await asyncio.start_server(silent, "127.0.0.1", 0, ssl=ctx)
        port = srv.sockets[0].getsockname()[1]
        try:
            with pytest.raises(EdgeLinkError, match="after 2 attempts"):
                await connect_with_backoff("127.0.0.1", port, 2, base_s=0.01,
                                           ssl=client_context(*load_dir(good, "device")),
                                           timeout_s=0.3)  # fmt: skip
        finally:
            srv.close()

    t0 = time.monotonic()
    asyncio.run(main())
    assert time.monotonic() - t0 < 3


def test_cloud_refuses_plain_tcp_off_loopback(tmp_path) -> None:
    from kai.cloud.server import serve

    with pytest.raises(ValueError, match=r"refusing plain TCP on 0\.0\.0\.0"):
        asyncio.run(serve(tmp_path, "0.0.0.0", 0))


def test_echo_line_names_peer_rep_and_bytes() -> None:
    from kai.cloud.server import echo_line

    line = echo_line((7, "r6_bottleneck", 2, 0.1, 0.2, 0.31), 16, "fuyutsuki")
    assert "fuyutsuki" in line
    assert "window      7" in line
    assert "r6_bottleneck" in line
    assert "16 B" in line
    assert "class 2" in line
    assert "0.31 ms" in line
