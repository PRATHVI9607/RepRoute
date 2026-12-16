"""Cloud plane: decode frames, check the contract hash, run the matching head, reply."""

from __future__ import annotations

import asyncio
import contextlib
import ipaddress
import json
import logging
import socket
import ssl
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import typer

from kai.cloud.heads import HeadZoo
from kai.contracts import frame as fr
from kai.contracts.representation import RAW_REP_ID, REP_CODES
from kai.edge.bundle import load_bundle
from kai.link.framing import DECISION_CODE, PING_CODE, Reply, pack_reply, read_frame
from kai.link.tls import load_dir, peer_name, server_context

RAW_CODE = REP_CODES[RAW_REP_ID]
TelemetryCallback = Callable[[int, str, int, float, float, float], None]
TelemetryEvent = tuple[int, str, int, float, float, float]
RecordCallback = Callable[[TelemetryEvent, int, str], None]  # event, payload_bytes, peer
logger = logging.getLogger(__name__)


@dataclass
class Hold:
    """What the cloud holds for one stream (connection): the last edge decision and the sequence
    number (frame window_id) it came with. Frames older than `seq` are ignored (ADR 0033)."""

    seq: int = -1
    decision: int = -1


class CloudServer:
    def __init__(
        self,
        zoo: HeadZoo,
        on_decision: TelemetryCallback | None = None,
        on_record: RecordCallback | None = None,
    ) -> None:
        self.zoo = zoo
        self.on_record = on_record
        self.hold = Hold()  # the stream of `handle`; `serve_client` makes one per connection
        self.frames = 0
        self.on_decision = on_decision

    def handle(
        self, frame: fr.Frame, pending: dict[int, dict[int, int]], hold: Hold | None = None
    ) -> Reply:
        """Decide one frame. `pending` pairs the two copies of an audited window."""
        reply, event = self._decide(frame, pending, hold or self.hold)
        self._emit(event)
        return reply

    def _decide(
        self, frame: fr.Frame, pending: dict[int, dict[int, int]], hold: Hold
    ) -> tuple[Reply, TelemetryEvent | None]:
        """The reply plus the telemetry event, which the caller emits once the reply is sent."""
        if frame.rep_code == PING_CODE:
            return Reply(frame.window_id, PING_CODE, "PONG"), None
        if frame.rep_code == DECISION_CODE:  # the edge decided (b14, ADR 0033): hold, no head
            return self._hold_decision(frame, hold)
        rep = self.zoo.by_hash.get(frame.contract_hash)
        if rep is None or REP_CODES[rep.rep_id] != frame.rep_code:
            # the edge runs a codec or encoder version this cloud holds no head for
            return Reply(frame.window_id, frame.rep_code, "NEEDS_BUNDLE"), None
        t0 = time.perf_counter_ns()
        try:
            decision, t_dec_ms, t_head_ms = self.zoo.decide_timed(rep.rep_id, frame.payload)
        except Exception:  # CRC-valid but undecodable: answer it, keep the connection
            logger.exception(
                "undecodable payload for window_id=%d rep_id=%s", frame.window_id, rep.rep_id
            )
            return Reply(frame.window_id, frame.rep_code, "BAD_PAYLOAD"), None
        cloud_ms = (time.perf_counter_ns() - t0) / 1e6
        self.frames += 1
        event = (frame.window_id, rep.rep_id, decision, t_dec_ms, t_head_ms, cloud_ms)
        seen = pending.setdefault(frame.window_id, {})
        seen[frame.rep_code] = decision
        disagreed = -1
        if (
            len(seen) == 2 and RAW_CODE in seen
        ):  # audit pair complete: compare with the raw decision
            other = next(v for k, v in seen.items() if k != RAW_CODE)
            disagreed = int(other != seen[RAW_CODE])
            del pending[frame.window_id]
        elif len(pending) > 4096:  # unaudited windows never complete a pair: bound the memory
            pending.pop(next(iter(pending)))
        return Reply(frame.window_id, frame.rep_code, "OK", decision, cloud_ms, disagreed), event

    def _hold_decision(self, frame: fr.Frame, hold: Hold) -> tuple[Reply, TelemetryEvent | None]:
        if len(frame.payload) != 1:
            return Reply(frame.window_id, frame.rep_code, "BAD_PAYLOAD"), None
        if frame.window_id < hold.seq:  # older than what is held: ignore, reply with the hold
            return Reply(frame.window_id, frame.rep_code, "STALE", hold.decision), None
        hold.seq, hold.decision = frame.window_id, frame.payload[0]
        self.frames += 1
        event = (frame.window_id, "edge_decision", hold.decision, 0.0, 0.0, 0.0)
        return Reply(frame.window_id, frame.rep_code, "OK", hold.decision), event

    def _emit(self, event: TelemetryEvent | None, payload_bytes: int = 0, peer: str = "") -> None:
        if event is None or (self.on_decision is None and self.on_record is None):
            return
        try:
            if self.on_decision is not None:
                self.on_decision(*event)
            if self.on_record is not None:
                self.on_record(event, payload_bytes, peer)
        except Exception:
            logger.warning(
                "Telemetry callback failed for window_id=%d rep_id=%s",
                event[0],
                event[1],
                exc_info=True,
            )

    async def serve_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        pending: dict[int, dict[int, int]] = {}
        hold = Hold()
        peer = peer_name(writer)
        if peer is None:
            addr = writer.get_extra_info("peername")
            peer = f"{addr[0]}:{addr[1]}" if addr else "unknown"
        _keepalive(writer)
        try:
            while True:
                frame = await read_frame(reader)
                reply, event = self._decide(frame, pending, hold)
                writer.write(pack_reply(reply))
                await writer.drain()
                self._emit(
                    event, len(frame.payload), peer
                )  # after the reply: telemetry I/O must not delay the ack
        except (asyncio.IncompleteReadError, OSError):
            pass  # client closed, the TLS stream broke, or keepalive found the peer gone
        except fr.FrameError:
            # a corrupt stream cannot be resynchronised: drop the connection
            logger.warning("dropping connection on a corrupt frame", exc_info=True)
        finally:
            writer.close()
            with contextlib.suppress(ConnectionError):
                await writer.wait_closed()


def echo_line(event: TelemetryEvent, payload_bytes: int, peer: str) -> str:
    """One terminal line per decided frame: who sent it, which representation, how big."""
    window_id, rep_id, decision, _, _, cloud_ms = event
    return (
        f"{peer:>21}  window {window_id:>6}  {rep_id:<14} {payload_bytes:>6} B  "
        f"class {decision}  cloud {cloud_ms:6.2f} ms"
    )


def _keepalive(writer: asyncio.StreamWriter, idle_s: int = 30, interval_s: int = 10) -> None:
    """TCP keepalive: a peer that vanished (Wi-Fi drop) frees its task in ~idle + 3 intervals."""
    sock = writer.get_extra_info("socket")
    if sock is None:
        return
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
    opts = (("TCP_KEEPIDLE", idle_s), ("TCP_KEEPINTVL", interval_s), ("TCP_KEEPCNT", 3))
    for name, value in opts:
        if hasattr(socket, name):  # Linux; other platforms keep the OS defaults
            sock.setsockopt(socket.IPPROTO_TCP, getattr(socket, name), value)


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


async def serve(
    bundle_dir: Path,
    host: str,
    port: int,
    telemetry_out: Path | None = None,
    ssl_context: ssl.SSLContext | None = None,
    allow_plain: bool = False,
    echo: bool = False,
) -> None:
    if ssl_context is None and not allow_plain and not _is_loopback(host):
        raise ValueError(
            f"refusing plain TCP on {host}: any host on the network could send frames. "
            "Pass --tls-dir, bind 127.0.0.1, or --allow-plain on a network you trust."
        )
    load_bundle(bundle_dir)  # refuse to serve a bundle whose files no longer match its manifest
    sink = None
    on_record = None
    if telemetry_out is not None:
        telemetry_out.parent.mkdir(parents=True, exist_ok=True)
        sink = telemetry_out.open("a", encoding="utf-8")

        def _on_record(event: TelemetryEvent, payload_bytes: int, peer: str) -> None:
            window_id, rep_id, decision, t_dec_ms, t_head_ms, cloud_ms = event
            record = {
                "window_id": window_id,
                "rep_id": rep_id,
                "decision": decision,
                "measured_cloud_dec_ms": t_dec_ms,
                "measured_cloud_head_ms": t_head_ms,
                "cloud_ms": cloud_ms,
                "t_unix": time.time(),
                "payload_bytes": payload_bytes,
                "peer": peer,
            }
            sink.write(json.dumps(record) + "\n")
            sink.flush()

        on_record = _on_record

    if echo:  # one line per decided frame, for watching a live demo in the terminal
        to_file = on_record

        def _echo(event: TelemetryEvent, payload_bytes: int, peer: str) -> None:
            print(echo_line(event, payload_bytes, peer), flush=True)
            if to_file is not None:
                to_file(event, payload_bytes, peer)

        on_record = _echo

    server = CloudServer(HeadZoo(bundle_dir), on_record=on_record)
    try:
        async with await asyncio.start_server(
            server.serve_client, host, port, ssl=ssl_context
        ) as srv:
            await srv.serve_forever()
    finally:
        if sink is not None:
            sink.close()


def main(
    bundle: Path,
    host: str = "0.0.0.0",
    port: int = 7400,
    telemetry_out: Path | None = None,
    tls_dir: Path | None = None,
    allow_plain: bool = False,
    echo: bool = False,
) -> None:
    """Run the cloud server for one calibration bundle (mutual TLS when `tls_dir` is given)."""
    ctx = server_context(*load_dir(tls_dir, "cloud")) if tls_dir else None
    asyncio.run(serve(bundle, host, port, telemetry_out, ctx, allow_plain, echo))


if __name__ == "__main__":
    typer.run(main)
