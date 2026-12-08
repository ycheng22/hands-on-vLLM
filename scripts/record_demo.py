"""Record scripts/demo.sh as an asciinema v2 cast, and render a cast to a GIF (no extra tools).

    python -m scripts.record_demo record --out docs/demo/demo.cast --hold 120   # WSL, needs GPU
    python -m scripts.record_demo gif docs/demo/demo.cast docs/demo/demo.gif     # Pillow only

`record` keeps the demo (vLLM + /extract app) up for --hold seconds after the last step, so
the UI at http://localhost:8080/ can be screenshotted, then stops it with SIGINT.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import time
from pathlib import Path

COLS, ROWS = 110, 34


def record(out: Path, hold: float) -> int:
    out.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        ["bash", "scripts/demo.sh"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        start_new_session=True,
    )
    t0 = time.time()
    with out.open("w", encoding="utf-8", newline="\n") as f:
        header = {"version": 2, "width": COLS, "height": ROWS, "timestamp": int(t0)}
        f.write(json.dumps(header) + "\n")
        f.write(json.dumps([0.0, "o", "$ bash scripts/demo.sh\r\n"]) + "\n")
        for line in proc.stdout:  # type: ignore[union-attr]
            f.write(json.dumps([round(time.time() - t0, 3), "o", line.rstrip("\n") + "\r\n"]))
            f.write("\n")
            f.flush()
            print(line, end="", flush=True)
            if line.startswith("== UI:"):
                print(f"[record] holding {hold:.0f} s for screenshots", flush=True)
                time.sleep(hold)
                os.killpg(proc.pid, signal.SIGINT)
                break
    proc.wait(timeout=120)
    return 0


def render_gif(cast: Path, out: Path, font_size: int = 15) -> int:
    from matplotlib import font_manager
    from PIL import Image, ImageDraw, ImageFont

    lines = cast.read_text(encoding="utf-8").splitlines()
    header = json.loads(lines[0])
    cols, rows = header.get("width", COLS), header.get("height", ROWS)
    events = [json.loads(x) for x in lines[1:] if x.strip()]
    font = ImageFont.truetype(font_manager.findfont("DejaVu Sans Mono"), font_size)
    cw = font.getbbox("M")[2]
    lh = int(font_size * 1.35)
    pad = 16
    size = (cols * cw + 2 * pad, rows * lh + 2 * pad)
    bg, fg, accent, cmd = "#111827", "#e5e7eb", "#60a5fa", "#a3e635"

    def frame(screen: list[str]) -> Image.Image:
        img = Image.new("RGB", size, bg)
        d = ImageDraw.Draw(img)
        for i, text in enumerate(screen[-rows:]):
            color = accent if text.startswith("== ") else cmd if text.startswith("$ ") else fg
            d.text((pad, pad + i * lh), text[:cols], font=font, fill=color)
        return img

    # Group output into bursts; long bursts scroll in chunks of 6 lines like a terminal.
    screen: list[str] = []
    frames: list[Image.Image] = []
    durations: list[int] = []
    i = 0
    while i < len(events):
        t = events[i][0]
        burst = []
        while i < len(events) and events[i][0] - t < 0.3:
            burst += events[i][2].replace("\r", "").splitlines()
            i += 1
        gap = (events[i][0] - t) if i < len(events) else 5.0
        for k in range(0, len(burst), 6):
            screen += burst[k : k + 6]
            last = k + 6 >= len(burst)
            frames.append(frame(screen))
            durations.append(int(1000 * min(max(gap, 2.0), 4.0)) if last else 500)
    durations[-1] = 5000
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=durations, loop=0)
    print(f"{out}: {len(frames)} frames, {sum(durations) / 1000:.0f} s")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("--out", type=Path, default=Path("docs/demo/demo.cast"))
    r.add_argument("--hold", type=float, default=120)
    g = sub.add_parser("gif")
    g.add_argument("cast", type=Path)
    g.add_argument("out", type=Path)
    args = p.parse_args(argv)
    return record(args.out, args.hold) if args.cmd == "record" else render_gif(args.cast, args.out)


if __name__ == "__main__":
    raise SystemExit(main())
