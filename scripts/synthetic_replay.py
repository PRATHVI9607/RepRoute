"""Exercise mock decisions over localhost, not Kai's model or certificate.

Example: python -m scripts.synthetic_replay --count 10 --out /tmp/kai-synthetic
Requires the project's cloud dependencies.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

from kai.cloud.server import CloudServer
from kai.contracts.frame import Frame, pack
from kai.link.framing import DECISION_CODE, read_reply


async def replay(count: int) -> list[dict]:
    if count <= 0:
        raise ValueError("count must be positive")
    server = CloudServer(None)  # type: ignore[arg-type]  # decision frames do not use a head zoo
    listener = await asyncio.start_server(server.serve_client, "127.0.0.1", 0)
    writer = None
    try:
        port = listener.sockets[0].getsockname()[1]
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        rows = []
        for i in range(count):
            # A deterministic artificial window, not an EEG recording.
            window = [i % 5] * 32
            decision = sum(window) // len(window)
            frame = Frame(DECISION_CODE, b"\0" * 4, i, time.time_ns(), bytes([decision]))
            start = time.perf_counter_ns()
            writer.write(pack(frame))
            await writer.drain()
            reply = await read_reply(reader)
            elapsed = (time.perf_counter_ns() - start) / 1e6
            if (reply.window_id, reply.rep_code, reply.status, reply.decision) != (
                i,
                DECISION_CODE,
                "OK",
                decision,
            ):
                raise RuntimeError("unexpected cloud reply")
            rows.append(
                {
                    "window_id": i,
                    "decision": decision,
                    "reply_decision": reply.decision,
                    "status": reply.status,
                    "wire_bytes": frame.wire_bytes,
                    "round_trip_ms": elapsed,
                }
            )
        return rows
    finally:
        if writer is not None:
            writer.close()
            await writer.wait_closed()
        listener.close()
        await listener.wait_closed()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.count <= 0:
        parser.error("--count must be positive")
    paths = [args.out / "windows.jsonl", args.out / "summary.json"]
    if any(path.exists() for path in paths):
        parser.error("output files already exist; choose another directory")
    rows = asyncio.run(replay(args.count))
    args.out.mkdir(parents=True, exist_ok=True)
    with paths[0].open("x") as stream:
        stream.writelines(json.dumps(row) + "\n" for row in rows)
    summary = {
        "synthetic": True,
        "certified": False,
        "n_windows": len(rows),
        "description": "Mock decisions; no model, representation selection, or certificate.",
    }
    with paths[1].open("x") as stream:
        json.dump(summary, stream, indent=2)
        stream.write("\n")
    print(f"Saved synthetic, uncertified replay to {args.out}")


if __name__ == "__main__":
    main()
