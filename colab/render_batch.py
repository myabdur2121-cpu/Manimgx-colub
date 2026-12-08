#!/usr/bin/env python3
"""Render scenes sequentially in one Colab process, reusing ManimGX's GPU and pipelines."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Sequence


def configure_colab_vulkan() -> dict[str, str]:
    """Register Colab's mounted NVIDIA driver libraries before importing ManimGX."""
    library_dir = Path("/usr/lib64-nvidia")
    glx = library_dir / "libGLX_nvidia.so.0"
    egl = library_dir / "libEGL_nvidia.so.0"
    if not glx.is_file() or not egl.is_file():
        raise SystemExit(
            "Colab's NVIDIA Vulkan libraries were not found under /usr/lib64-nvidia. "
            "Select a GPU runtime; refusing to use software rendering."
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
    return {"vulkan_icd": str(icd), "egl_vendor": str(egl_vendor)}


def scene_spec(value: str) -> tuple[Path, str | None]:
    """Parse `scene.py` or `scene.py:SceneClass`."""
    path_text, separator, class_name = value.rpartition(":")
    if separator and path_text.endswith(".py"):
        return Path(path_text).expanduser().resolve(), class_name or None
    return Path(value).expanduser().resolve(), None


def load_scene(path: Path, name: str | None, index: int, m: object) -> tuple[type, str]:
    """Import a scene file and select the named class or its only Scene subclass."""
    if not path.is_file():
        raise SystemExit(f"Scene file not found: {path}")
    module_name = f"manimgx_colab_scene_{index}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"Cannot import scene file: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)

    base = m.Scene
    if name:
        candidate = getattr(module, name, None)
        if not isinstance(candidate, type) or not issubclass(candidate, base):
            raise SystemExit(f"{name!r} in {path} is not a ManimGX Scene subclass")
        return candidate, name

    candidates = [
        value
        for value in vars(module).values()
        if isinstance(value, type)
        and value.__module__ == module_name
        and value is not base
        and issubclass(value, base)
    ]
    if len(candidates) != 1:
        names = ", ".join(candidate.__name__ for candidate in candidates) or "none"
        raise SystemExit(
            f"{path}: found {len(candidates)} scene classes ({names}); "
            "write the file as scene.py:SceneClass"
        )
    return candidates[0], candidates[0].__name__


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenes", nargs="+", help="scene.py or scene.py:SceneClass; rendered sequentially")
    parser.add_argument("--resolution", default="1920x1080", help="WIDTHxHEIGHT; default: 1920x1080")
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--preset", default="ultrafast")
    parser.add_argument("--crf", type=float, default=23)
    parser.add_argument("--output-dir", type=Path, default=Path("/content/manimgx-output"))
    args = parser.parse_args(argv)

    match = re.fullmatch(r"(\d+)x(\d+)", args.resolution)
    if not match:
        raise SystemExit("--resolution must be WIDTHxHEIGHT, for example 1920x1080")
    width, height = (int(part) for part in match.groups())
    if min(width, height) <= 0 or width % 2 or height % 2:
        raise SystemExit("H.264 export requires positive, even width and height")
    if args.fps <= 0:
        raise SystemExit("--fps must be positive")
    if not 0 <= args.crf <= 51:
        raise SystemExit("--crf must be between 0 and 51")

    gpu_setup = configure_colab_vulkan()
    import manimgx as m

    info = m._engine.adapter_info()
    if info.get("backend") != "Vulkan" or info.get("device_type") != "DiscreteGpu":
        raise SystemExit(
            "GPU guard failed; stopping rather than rendering on CPU: "
            + json.dumps(info, sort_keys=True)
        )
    print("Adapter:", json.dumps(info, sort_keys=True), flush=True)
    print("Manifests:", json.dumps(gpu_setup, sort_keys=True), flush=True)

    m.config.pixel_width, m.config.pixel_height = width, height
    m.config.frame_rate = args.fps
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Start adapter initialization before importing user scenes. Repeated Scene.render calls
    # below stay in this process and reuse the same wgpu device and compiled pipelines.
    m._engine.start_gpu()
    reports: list[dict[str, object]] = []
    for index, token in enumerate(args.scenes):
        source, class_name = scene_spec(token)
        scene_type, resolved_name = load_scene(source, class_name, index, m)
        output = args.output_dir / f"{index + 1:02d}-{source.stem}-{resolved_name}.mp4"
        # A scene module may change global config while importing; restore the batch settings.
        m.config.pixel_width, m.config.pixel_height = width, height
        m.config.frame_rate = args.fps
        started = time.perf_counter()
        film = scene_type().render(output, preset=args.preset, crf=args.crf)
        elapsed = time.perf_counter() - started
        if not output.is_file() or output.stat().st_size == 0:
            raise RuntimeError(f"Render returned without a valid output file: {output}")
        report: dict[str, object] = {
            "scene": f"{source}:{resolved_name}",
            "output": str(output),
            "duration_seconds": float(film.frame_count / film.fps),
            "render_call_seconds": round(elapsed, 4),
            "output_bytes": output.stat().st_size,
        }
        reports.append(report)
        print(json.dumps(report), flush=True)

    result = {
        "adapter": info,
        "settings": {"resolution": args.resolution, "fps": args.fps, "preset": args.preset, "crf": args.crf},
        "scenes": reports,
        "total_render_call_seconds": round(sum(float(item["render_call_seconds"]) for item in reports), 4),
        "note": "Scenes rendered sequentially in one process to reuse the GPU/device and pipeline caches.",
    }
    report_path = args.output_dir / "render-batch.json"
    report_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("Batch report:", report_path, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
