#!/usr/bin/env python3
"""Render one ManimGX scene using a documented low/medium/high resolution profile.

ManimGX's CLI does not accept Manim's -ql/-qm/-qh aliases. This wrapper maps those
familiar profile names to explicit output dimensions and frame rates, verifies the
GPU adapter, streams render output, and writes a JSON timing report beside the MP4.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from queue import Empty, Queue
from typing import Sequence

from diagnostics import check_gpu, _manimgx_command


PROFILES: dict[str, dict[str, object]] = {
    "ql": {"resolution": "854x480", "fps": 15},
    "qm": {"resolution": "1280x720", "fps": 30},
    "qh": {"resolution": "1920x1080", "fps": 60},
}
RENDER_TIME = re.compile(r"\(rendered in ([0-9]+(?:\.[0-9]+)?) s\)")
PRESETS = (
    "ultrafast", "superfast", "veryfast", "faster", "fast", "medium",
    "slow", "slower", "veryslow", "placebo",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene_file", type=Path, help="Python file that defines the ManimGX scene")
    parser.add_argument("--scene", help="Scene class name; omit if the file has one scene")
    parser.add_argument("--profile", choices=tuple(PROFILES), default="qm")
    parser.add_argument("--output", type=Path, default=Path("/content/render.mp4"))
    parser.add_argument("--preset", choices=PRESETS, default="ultrafast")
    parser.add_argument("--crf", type=float, default=25.0)
    parser.add_argument(
        "--experimental-fast-updates",
        action="store_true",
        help="opt in to experimental PhasedArray updater optimizations; default is unchanged",
    )
    args = parser.parse_args(argv)

    scene_file = args.scene_file.expanduser().resolve()
    if not scene_file.is_file():
        parser.error(f"scene file not found: {scene_file}")
    if not 0 <= args.crf <= 51:
        parser.error("--crf must be between 0 and 51")

    profile = PROFILES[args.profile]
    resolution = str(profile["resolution"])
    fps = int(profile["fps"])
    adapter = check_gpu()
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    command = [
        _manimgx_command(), "render", str(scene_file),
    ]
    if args.scene:
        command.append(args.scene)
    command.extend([
        "-o", str(output),
        "-r", resolution,
        "--fps", str(fps),
        "--preset", args.preset,
        "--crf", str(args.crf),
    ])

    print(f"Profile {args.profile}: {resolution} at {fps} fps", flush=True)
    print(f"Adapter: {json.dumps(adapter, sort_keys=True)}", flush=True)
    print(
        "Experimental fast updates:", "ON" if args.experimental_fast_updates else "OFF",
        flush=True,
    )
    print("Command:", " ".join(command), flush=True)

    child_env = os.environ.copy()
    child_env.pop("MANIMGX_EXPERIMENTAL_FAST_UPDATES", None)
    if args.experimental_fast_updates:
        child_env["MANIMGX_EXPERIMENTAL_FAST_UPDATES"] = "1"

    lines: list[str] = []
    messages: Queue[str | None] = Queue()
    started = time.perf_counter()
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=child_env,
    )

    def read_output() -> None:
        assert process.stdout is not None
        try:
            for line in process.stdout:
                messages.put(line)
        finally:
            messages.put(None)

    threading.Thread(target=read_output, daemon=True).start()
    stream_closed = False
    while not stream_closed:
        try:
            line = messages.get(timeout=5)
            if line is None:
                stream_closed = True
            else:
                lines.append(line)
                print(line, end="", flush=True)
        except Empty:
            print(f"RENDER_HEARTBEAT elapsed={time.perf_counter() - started:.0f}s", flush=True)

    return_code = process.wait()
    wall_seconds = time.perf_counter() - started
    combined = "".join(lines)
    match = RENDER_TIME.search(combined)
    renderer_seconds = float(match.group(1)) if match else None

    report = {
        "scene_file": str(scene_file),
        "scene": args.scene,
        "profile": args.profile,
        "resolution": resolution,
        "fps": fps,
        "preset": args.preset,
        "crf": args.crf,
        "experimental_fast_updates": args.experimental_fast_updates,
        "adapter": adapter,
        "command": command,
        "exit_code": return_code,
        "wall_seconds": round(wall_seconds, 4),
        "renderer_seconds": renderer_seconds,
        "output": str(output),
        "output_bytes": output.stat().st_size if output.is_file() else 0,
        "output_sha256": sha256(output) if output.is_file() else None,
    }
    report_path = output.with_suffix(output.suffix + ".json")
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Render report:", json.dumps(report, sort_keys=True), flush=True)
    print("Report file:", report_path, flush=True)

    if return_code != 0 or not output.is_file() or output.stat().st_size == 0:
        print(combined, file=sys.stderr)
        return return_code or 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
