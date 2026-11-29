# ruff: noqa: E501, PLW1510  (one-off screenshot helpers, not library code)
"""Take a REAL screenshot of a real terminal: open kitty (light theme) on Hyprland, type the
commands into an interactive bash via kitty remote control, wait for them to finish, grab the
window with grim, close it.

Usage: python scripts/shots/terminal_shot.py <out.png> <kitty.conf> <bashrc> <wait-for text>
                                              <WxH> <cmd> [<cmd> ...]
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

out, conf, rc, until, size, *cmds = sys.argv[1:]
w, h = size.split("x")
sock = f"/tmp/kaishot-{os.getpid()}"
cls = f"kaishot{os.getpid()}"
subprocess.run(
    ["hyprctl", "dispatch",  # Hyprland >= 0.57: dispatch takes a Lua dispatcher
     f'hl.dsp.exec_cmd("kitty --class {cls} --config {conf} --listen-on unix:{sock} '
     f'bash --rcfile {rc}", {{float = true, size = "{w} {h}"}})'],
    check=True, capture_output=True,
)  # fmt: skip
kit = ["kitty", "@", "--to", f"unix:{sock}"]
for _ in range(100):
    if Path(sock).exists():
        break
    time.sleep(0.1)
time.sleep(1.0)
subprocess.run([*kit, "send-text", "clear\n"], check=True)
time.sleep(0.5)
PROMPT = "hikigaya@kai:~/KAI$"


def screen() -> str:
    return subprocess.run([*kit, "get-text"], capture_output=True, text=True).stdout


for c in cmds:
    before = screen().count(PROMPT)
    subprocess.run([*kit, "send-text", c + "\n"], check=True)
    if c.endswith("\\"):  # continuation line: the command has not run yet
        time.sleep(0.3)
        continue
    deadline = time.time() + 600  # wait for the prompt to come back before typing the next one
    while time.time() < deadline:
        text = screen()
        if text.count(PROMPT) > before and text.rstrip().endswith("$"):
            break
        time.sleep(0.5)
if until not in screen():
    raise SystemExit(f"expected text {until!r} not on screen")
time.sleep(0.8)  # let the last frame render
win = next(
    c
    for c in json.loads(
        subprocess.run(["hyprctl", "clients", "-j"], capture_output=True, text=True).stdout
    )
    if c["class"] == cls
)
(x, y), (ww, hh) = win["at"], win["size"]
# hide the mouse pointer for the grab (it redraws only after a move, so nudge it), then restore
cx, cy = (
    int(float(v))
    for v in subprocess.run(["hyprctl", "cursorpos"], capture_output=True, text=True).stdout.split(
        ","
    )
)


def hypr(code: str) -> None:
    subprocess.run(
        ["hyprctl", "eval" if code.startswith("hl.config") else "dispatch", code],
        check=False,
        capture_output=True,
    )


hypr("hl.config({cursor = {invisible = true}})")
try:
    hypr(f"hl.dsp.cursor.move({{x = {cx + 1}, y = {cy}}})")
    hypr(f"hl.dsp.cursor.move({{x = {cx}, y = {cy}}})")
    time.sleep(0.4)
    subprocess.run(["grim", "-g", f"{x},{y} {ww}x{hh}", out], check=True)
finally:
    hypr("hl.config({cursor = {invisible = false}})")
    hypr(f"hl.dsp.cursor.move({{x = {cx}, y = {cy}}})")
subprocess.run([*kit, "close-window"], check=False)
# crop the unused blank part of the terminal (pixels are not changed, only cut away)
from PIL import Image  # noqa: E402

img = Image.open(out).convert("RGB")
px = img.load()
bg = px[img.width // 2, img.height - 20]
m = 24  # skip the window border


def span(ink: list[bool], gap: int) -> tuple[int, int]:
    """First inked index to the last one before a blank run longer than `gap` (cuts a stray pointer)."""
    first = ink.index(True)
    last, blank = first, 0
    for k in range(first, len(ink)):
        if ink[k]:
            last, blank = k, 0
        elif (blank := blank + 1) > gap:
            break
    return first, last


rows_ink = [
    m <= j < img.height - m and sum(px[i, j] != bg for i in range(m, img.width - m, 2)) >= 3
    for j in range(img.height)
]
r0, r1 = span(rows_ink, 60)
cols_ink = [any(px[i, j] != bg for j in range(r0, r1 + 1, 2)) for i in range(img.width)]
c0, c1 = span([c and m <= i < img.width - m for i, c in enumerate(cols_ink)], 160)
rows, cols = [r0, r1], [c0, c1]
pad = 26
img.crop(
    (
        max(0, cols[0] - pad),
        max(0, rows[0] - pad),
        min(img.width, cols[-1] + pad),
        min(img.height, rows[-1] + pad),
    )
).save(out)
print(out)
