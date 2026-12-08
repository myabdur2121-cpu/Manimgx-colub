#!/usr/bin/env python3
"""GPU checks and repeatable render timing for the ManimGX Colab profile."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Sequence


VENV = Path("/content/manimgx-venv")
RENDER_TIME = re.compile(r"\(rendered in ([0-9]+(?:\.[0-9]+)?) s\)")


def _python() -> Path:
    """Return the Python from the Colab ManimGX environment."""
    python = VENV / "bin" / "python"
    if python.exists():
        return python
    if importlib_util_find("manimgx"):
        return Path(sys.executable)
    raise SystemExit(
        "ManimGX is not installed. Run the notebook setup cell first, or create "
        "/content/manimgx-venv with the official wheel."
    )


def importlib_util_find(name: str) -> bool:
    """Check whether a package is importable from the current Python."""
    from importlib.util import find_spec

    return find_spec(name) is not None


def _manimgx_command() -> str:
    """Find the CLI in the dedicated venv or the active Colab kernel."""
    command = VENV / "bin" / "manimgx"
    if command.exists():
        return str(command)
    found = shutil.which("manimgx")
    if found:
        return found
    raise SystemExit("manimgx CLI was not found; install the official wheel first.")


def configure_colab_vulkan() -> None:
    """Register Colab's mounted NVIDIA driver libraries with Vulkan and EGL.

    Colab GPU containers can expose CUDA and `nvidia-smi` but omit the Vulkan/EGL
    manifests. ManimGX uses wgpu/Vulkan, so without these manifests wgpu may silently
    select the wheel's CPU lavapipe fallback.
    """
    library_dir = Path("/usr/lib64-nvidia")
    glx = library_dir / "libGLX_nvidia.so.0"
    egl = library_dir / "libEGL_nvidia.so.0"
    if not glx.is_file() or not egl.is_file():
        raise SystemExit(
            "Colab's NVIDIA Vulkan user-space libraries were not found under "
            "/usr/lib64-nvidia. Select a GPU runtime and check that the NVIDIA "
            "driver is exposed; refusing to benchmark a CPU fallback."
        )

    icd = Path("/content/manimgx-nvidia-icd.json")
    egl_vendor = Path("/content/manimgx-nvidia-egl.json")
    icd.write_text(
        json.dumps({
            "file_format_version": "1.0.0",
            "ICD": {"library_path": str(glx), "api_version": "1.3.0"},
        }),
        encoding="utf-8",
    )
    egl_vendor.write_text(
        json.dumps({
            "file_format_version": "1.0.0",
            "ICD": {"library_path": str(egl)},
        }),
        encoding="utf-8",
    )
    os.environ["VK_DRIVER_FILES"] = str(icd)
    os.environ["VK_ICD_FILENAMES"] = str(icd)
    os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(egl_vendor)
    os.environ["LD_LIBRARY_PATH"] = f"{library_dir}:{os.environ.get('LD_LIBRARY_PATH', '')}"


def _adapter_info() -> dict[str, str]:
    code = (
        "import json, manimgx; "
        "print(json.dumps(manimgx._engine.adapter_info()))"
    )
    result = subprocess.run(
        [str(_python()), "-c", code],
        check=True,
        capture_output=True,
        text=True,
    )
    # Native extension / driver diagnostics can print informational lines first.
    for line in reversed(result.stdout.splitlines()):
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return {str(key): str(item) for key, item in value.items()}
    raise RuntimeError(f"ManimGX returned no adapter information:\n{result.stdout}")


def check_gpu(require_gpu: bool = True) -> dict[str, str]:
    """Print the adapter and fail if a GPU-only run would use a CPU adapter."""
    configure_colab_vulkan()
    info = _adapter_info()
    print("ManimGX wgpu adapter:")
    for key in ("name", "device_type", "backend", "vendor", "driver", "driver_info"):
        if info.get(key):
            print(f"  {key}: {info[key]}")
    if require_gpu and info.get("device_type") not in {"DiscreteGpu", "IntegratedGpu"}:
        raise SystemExit(
            "STOP: ManimGX selected a CPU/unknown adapter. Select a Colab GPU runtime, "
            "restart the runtime, and rerun setup. Do not benchmark this as a GPU render. "
            f"Adapter was {info.get('device_type', 'unknown')}: {info.get('name', 'unknown')}"
        )
    if require_gpu and info.get("backend") != "Vulkan":
        raise SystemExit(
            "STOP: expected the native Linux Vulkan GPU backend in Colab; "
            f"ManimGX reported {info.get('backend', 'unknown')}."
        )
    return info


def _render(
    scene: Path,
    output: Path,
    width: int,
    height: int,
    fps: int,
    preset: str,
) -> tuple[float, float | None, str]:
    command = [
        _manimgx_command(),
        "render",
        str(scene.resolve()),
        "-o",
        str(output.resolve()),
        "-r",
        f"{width}x{height}",
        "--fps",
        str(fps),
        "--preset",
        preset,
    ]
    started = time.perf_counter()
    result = subprocess.run(command, capture_output=True, text=True)
    wall_s = time.perf_counter() - started
    combined = result.stdout + result.stderr
    if result.returncode:
        raise RuntimeError(f"Render failed (exit {result.returncode}):\n{combined}")
    if not output.is_file() or output.stat().st_size == 0:
        raise RuntimeError(f"Render returned success but output is missing or empty: {output}\n{combined}")
    match = RENDER_TIME.search(combined)
    engine_s = float(match.group(1)) if match else None
    return wall_s, engine_s, combined.strip()


def benchmark(
    scene: Path,
    runs: int,
    width: int,
    height: int,
    fps: int,
    preset: str,
    output_dir: Path,
) -> dict[str, object]:
    """Run one discarded warm-up followed by measured renders."""
    if runs < 1:
        raise SystemExit("--runs must be at least 1")
    scene = scene.expanduser().resolve()
    if not scene.is_file():
        raise SystemExit(f"Scene does not exist: {scene}")
    check_gpu()
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Warm-up render (excluded from measured runs)...")
    warmup = output_dir / "warmup.mp4"
    wall, engine, _ = _render(scene, warmup, width, height, fps, preset)
    print(f"  wall={wall:.3f}s; renderer={engine if engine is not None else 'not reported'}s")
    warmup.unlink(missing_ok=True)
    warmup.with_name("warmup.storyboard.png").unlink(missing_ok=True)

    records: list[dict[str, object]] = []
    for index in range(1, runs + 1):
        output = output_dir / f"run-{index:02d}.mp4"
        wall, engine, _ = _render(scene, output, width, height, fps, preset)
        record: dict[str, object] = {
            "run": index,
            "wall_seconds": round(wall, 4),
            "renderer_seconds": engine,
            "output": str(output),
            "output_bytes": output.stat().st_size,
        }
        records.append(record)
        print(
            f"run {index:02d}: wall={wall:.3f}s; "
            f"renderer={engine if engine is not None else 'not reported'}s; "
            f"file={output.stat().st_size:,} bytes"
        )

    wall_times = [float(item["wall_seconds"]) for item in records]
    engine_times = [
        float(item["renderer_seconds"])
        for item in records
        if item["renderer_seconds"] is not None
    ]
    summary: dict[str, object] = {
        "scene": str(scene),
        "adapter": _adapter_info(),
        "settings": {
            "runs_after_warmup": runs,
            "resolution": f"{width}x{height}",
            "fps": fps,
            "preset": preset,
        },
        "warmup": {"wall_seconds": round(wall, 4), "renderer_seconds": engine},
        "runs": records,
        "median_wall_seconds": round(statistics.median(wall_times), 4),
        "median_renderer_seconds": round(statistics.median(engine_times), 4) if engine_times else None,
        "note": "Colab GPU allocation and contention vary; compare only matched hardware/settings.",
    }
    report = output_dir / "benchmark.json"
    report.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nMedian wall time: {summary['median_wall_seconds']}s")
    if summary["median_renderer_seconds"] is not None:
        print(f"Median renderer time: {summary['median_renderer_seconds']}s")
    print(f"Report: {report}")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("doctor", help="show the adapter and require a real GPU")
    bench = subparsers.add_parser("bench", help="warm up once, then time repeated renders")
    bench.add_argument("scene", type=Path)
    bench.add_argument("--runs", type=int, default=3)
    bench.add_argument("--width", type=int, default=1920)
    bench.add_argument("--height", type=int, default=1080)
    bench.add_argument("--fps", type=int, default=60)
    bench.add_argument("--preset", default="ultrafast")
    bench.add_argument("--output-dir", type=Path, default=Path("/content/manimgx-benchmark"))
    args = parser.parse_args(argv)

    if args.command == "doctor":
        check_gpu()
        print("GPU check passed.")
        return 0
    benchmark(args.scene, args.runs, args.width, args.height, args.fps, args.preset, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
