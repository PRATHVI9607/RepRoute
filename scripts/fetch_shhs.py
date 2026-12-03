"""Fetch a pre-registered random subset of SHHS visit 1 (NSRR, sleepdata.org) into
transfer/shhs/data/raw. Resume-safe; every file is checked against the md5 of the NSRR listing.

Order (pre-registration 2026-11-10): download the shhs1 dataset CSV, log the release, draw the
participants with `kai.data.shhs.select_participants`, write `selected.json` BEFORE any signal
file is fetched, then fetch each night's EDF and NSRR XML.

The token is read from ~/.config/nsrr-token and is never printed or logged (it is scrubbed from
every error text). TLS verification stays ON; sleepdata.org serves an incomplete certificate
chain, so the CA bundle ~/.config/nsrr/ca-bundle.pem is used when it exists.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import ssl
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

API = "https://sleepdata.org/api/v1/datasets/shhs/files.json"
FILES = "https://sleepdata.org/datasets/shhs/files/a/{token}/m/nsrr-gem-v0-7-0/{path}"
RELEASE = "0.21.0"
CSV_DIR = "datasets"
CSV_NAME = f"shhs1-dataset-{RELEASE}.csv"
EDF_DIR = "polysomnography/edfs/shhs1"
XML_DIR = "polysomnography/annotations-events-nsrr/shhs1"
TOKEN_FILE = Path("~/.config/nsrr-token").expanduser()
CA_FILE = Path("~/.config/nsrr/ca-bundle.pem").expanduser()
RETRIES = 3
DEFAULT_DEST = Path(__file__).resolve().parents[1] / "transfer" / "shhs" / "data" / "raw"


def scrub(text: str, token: str) -> str:
    return text.replace(token, "<token>") if token else text


def listing_url(folder: str, token: str) -> str:
    return f"{API}?{urllib.parse.urlencode({'path': folder, 'auth_token': token})}"


def file_url(full_path: str, token: str) -> str:
    return FILES.format(token=token, path=urllib.parse.quote(full_path))


def md5_of(path: Path) -> str:
    h = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def up_to_date(path: Path, md5: str) -> bool:
    return path.is_file() and md5_of(path) == md5


def night_paths(nsrrid: int) -> tuple[str, str]:
    return f"{EDF_DIR}/shhs1-{nsrrid}.edf", f"{XML_DIR}/shhs1-{nsrrid}-nsrr.xml"


def _open(url: str, token: str, ctx: ssl.SSLContext) -> Any:
    try:
        return urllib.request.urlopen(url, context=ctx, timeout=120)
    except Exception as e:  # noqa: BLE001 — the URL carries the token: re-raise without it
        raise RuntimeError(scrub(f"{type(e).__name__}: {e}", token)) from None


def list_folder(folder: str, token: str, ctx: ssl.SSLContext) -> dict[str, dict]:
    with _open(listing_url(folder, token), token, ctx) as r:
        rows = json.load(r)
    return {row["full_path"]: row for row in rows if row.get("is_file")}


def download(full_path: str, md5: str, dest: Path, token: str, ctx: ssl.SSLContext) -> str:
    """Fetch one file to `dest/full_path` via `.part`; returns 'skipped' or 'downloaded'."""
    out = dest / full_path
    if up_to_date(out, md5):
        return "skipped"
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.name + ".part")
    err = ""
    for attempt in range(RETRIES):
        try:
            with _open(file_url(full_path, token), token, ctx) as r, part.open("wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            if md5_of(part) == md5:
                part.rename(out)
                return "downloaded"
            err = "md5 mismatch"
        except (RuntimeError, OSError) as e:
            err = scrub(str(e), token)
        part.unlink(missing_ok=True)
        time.sleep(2**attempt)
    raise RuntimeError(f"{full_path}: {err} after {RETRIES} tries")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--jobs", type=int, default=8, help="nights fetched in parallel")
    ap.add_argument("--dry-run", action="store_true", help="list what would be fetched")
    args = ap.parse_args(argv)

    from kai.data.shhs import select_participants  # numpy/scipy only needed here

    token = TOKEN_FILE.read_text().strip()
    ctx = ssl.create_default_context(cafile=str(CA_FILE) if CA_FILE.exists() else None)
    try:
        csv_path = f"{CSV_DIR}/{CSV_NAME}"
        meta = list_folder(CSV_DIR, token, ctx)[csv_path]
        print(f"SHHS release {RELEASE}: {csv_path} ({meta['file_size']} bytes)")
        if args.dry_run:
            print("dry run: would download the CSV, draw participants, then fetch per night:")
        else:
            download(csv_path, meta["file_checksum_md5"], args.dest, token, ctx)
        if args.dry_run and not (args.dest / csv_path).is_file():
            print(f"  {EDF_DIR}/shhs1-<id>.edf and {XML_DIR}/shhs1-<id>-nsrr.xml for {args.n} ids")
            return 0
        with (args.dest / csv_path).open(newline="", encoding="utf-8-sig") as f:
            ids = [int(r["nsrrid"]) for r in csv.DictReader(io.StringIO(f.read()))]
        chosen = select_participants(ids, args.n)
        print(f"{len(ids)} shhs1 participants, selected {len(chosen)}")
        if args.dry_run:
            for i in chosen:
                print("  " + "  ".join(night_paths(i)))
            return 0
        sel = args.dest / "selected.json"
        sel.write_text(json.dumps({"release": RELEASE, "nsrrid": chosen}))  # before any signal
        folders = {d: list_folder(d, token, ctx) for d in (EDF_DIR, XML_DIR)}

        def night(k: int, i: int) -> int:
            bad = 0
            for p in night_paths(i):
                row = folders[p.rsplit("/", 1)[0]].get(p)
                if row is None:  # no recording on NSRR: the loader drops and counts this night
                    print(f"MISSING {p}: not in the NSRR listing", flush=True)
                    continue
                try:
                    state = download(p, row["file_checksum_md5"], args.dest, token, ctx)
                except RuntimeError as e:
                    bad += 1
                    print(f"FAIL {e}", file=sys.stderr, flush=True)
                else:
                    print(f"[{k}/{len(chosen)}] {state} {p}", flush=True)
            return bad

        # NSRR caps each connection at a few hundred KiB/s; a few parallel nights fill the link
        with ThreadPoolExecutor(args.jobs) as pool:
            failed = sum(pool.map(lambda a: night(*a), enumerate(chosen, 1)))
        return 1 if failed else 0
    except (RuntimeError, OSError, KeyError) as e:
        print(f"error: {scrub(str(e), token)}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
