"""``%%manimgx`` — a ManimGL-style write-run-watch loop for ManimGX on Colab.

Gives ManimGX the same daily notebook ergonomics that ``manimgl-colab``
gives ManimGL: write the scene in a cell, run it, watch the MP4 inline.

    import sys; sys.path.append("/content/Manimgx-colub/colab")
    import gx_magic; gx_magic.setup()

    %%manimgx -qh MyScene
    import manimgx as m
    class MyScene(m.Scene):
        def construct(self):
            self.play(m.Create(m.Circle()))

WHAT IT COVERS (and what it honestly cannot)
    quality flags   -ql 854x480/15, -qm 1280x720/30, -qh 1920x1080/60,
                    -qk 3840x2160/60 — plus --resolution/--fps overrides
    cache           scene-level replay: same cell + same settings =>
                    instant copy of the previous MP4 (--no-cache forces
                    a fresh render; the cache key includes source,
                    resolution, fps, preset, crf, flag set and wheel
                    version, so any change re-renders)
    display         inline HTML5 video after every render (--no-display
                    to skip; big files fall back to a path notice)
    download        %manimgx_download  — browser download of the last MP4
    plugins         %manimgx_plugins add /content/my_pkg — importable in
                    scenes via PYTHONPATH (ManimGX speaks the CE-style
                    API; ManimGL plugins are NOT compatible)
    latex           nothing to install: ManimGX bundles Typst + mitex,
                    so Tex works offline out of the box
    fast updates    --fast-updates passes the opt-in memoization flag
                    (verified bit-identical on T4, ~23% on PhasedArray)
    gpu guard       setup() registers the Vulkan/EGL manifests and
                    refuses to call a CPU adapter a GPU run (--cpu to
                    render on llvmpipe deliberately)
    NOT covered     partial-scene cache appends, warm resident worker,
                    pretty error reports — those live inside manimgl's
                    render loop and have no ManimGX equivalent yet.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import diagnostics  # noqa: E402  (same directory)

WORK = Path("/content/manimgx_magic")
CACHE = WORK / "cache"
QUALITY = {
    "-ql": ("854x480", 15),
    "-qm": ("1280x720", 30),
    "-qh": ("1920x1080", 60),
    "-qk": ("3840x2160", 60),
}
_state: dict = {"adapter": None, "plugins": [], "last_output": None,
                "renders": 0, "cache_hits": 0}


def _wheel_version() -> str:
    try:
        from importlib.metadata import version
        return version("manimgx")
    except Exception:
        return "unknown"


def _env() -> dict:
    env = dict(os.environ)
    env.setdefault("VK_DRIVER_FILES", "/content/icd.json")
    env.setdefault("VK_ICD_FILENAMES", "/content/icd.json")
    env.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES", "/content/egl.json")
    env["LD_LIBRARY_PATH"] = "/usr/lib64-nvidia:" + env.get("LD_LIBRARY_PATH", "")
    if _state["plugins"]:
        extra = os.pathsep.join(_state["plugins"])
        env["PYTHONPATH"] = extra + os.pathsep + env.get("PYTHONPATH", "")
    return env


def _parse_line(line: str) -> dict:
    opts = {"resolution": "1280x720", "fps": 30, "preset": "ultrafast",
            "crf": 23.0, "fast_updates": False, "cache": True,
            "display": True, "cpu": False, "scene": None}
    tokens = line.split()
    i = 0
    while i < len(tokens):
        t = tokens[i]
        if t in QUALITY:
            opts["resolution"], opts["fps"] = QUALITY[t]
        elif t == "--resolution":
            i += 1
            if i >= len(tokens) or not re.fullmatch(r"\d+x\d+", tokens[i]):
                raise ValueError("--resolution needs WIDTHxHEIGHT, e.g. 1920x1080")
            opts["resolution"] = tokens[i]
        elif t == "--fps":
            i += 1
            opts["fps"] = int(tokens[i])
        elif t == "--preset":
            i += 1
            opts["preset"] = tokens[i]
        elif t == "--crf":
            i += 1
            opts["crf"] = float(tokens[i])
        elif t == "--fast-updates":
            opts["fast_updates"] = True
        elif t == "--no-cache":
            opts["cache"] = False
        elif t == "--no-display":
            opts["display"] = False
        elif t == "--cpu":
            opts["cpu"] = True
        elif t.startswith("-"):
            raise ValueError(f"unknown option: {t}")
        else:
            opts["scene"] = t
        i += 1
    return opts


def _find_scene(source: str, requested: str | None) -> str:
    classes = re.findall(
        r"^class\s+(\w+)\s*\([^)]*Scene[^)]*\)\s*:", source, re.M)
    if requested:
        if requested not in classes:
            raise ValueError(
                f"scene '{requested}' not found in the cell "
                f"(saw: {', '.join(classes) or 'no Scene classes'})")
        return requested
    if len(classes) == 1:
        return classes[0]
    raise ValueError(
        "write exactly one Scene class in the cell, or name one on the "
        f"magic line (saw: {', '.join(classes) or 'none'})")


def _cache_key(source: str, opts: dict, scene: str) -> str:
    payload = json.dumps({
        "src": source, "scene": scene, "res": opts["resolution"],
        "fps": opts["fps"], "preset": opts["preset"], "crf": opts["crf"],
        "fast": opts["fast_updates"], "plugins": _state["plugins"],
        "wheel": _wheel_version(), "v": 1,
    }, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:24]


def _display_video(path: Path, note: str) -> None:
    from IPython.display import HTML, display
    size = path.stat().st_size
    if size <= 25 * 1024 * 1024:
        data = base64.b64encode(path.read_bytes()).decode()
        display(HTML(
            f'<div style="font:12px monospace; margin:4px 0;">{note}</div>'
            f'<video controls style="max-width:640px;" '
            f'src="data:video/mp4;base64,{data}"></video>'))
    else:
        display(HTML(
            f'<div style="font:12px monospace; margin:4px 0;">{note} — '
            f'{size/1048576:.1f} MB is too large to embed; file at '
            f'<b>{path}</b> (use %manimgx_download)</div>'))


def manimgx_cell(line: str, cell: str) -> None:
    opts = _parse_line(line)
    scene = _find_scene(cell, opts["scene"])
    if _state["adapter"] is None:
        setup(require_gpu=not opts["cpu"], _register=False)
    WORK.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    out = WORK / f"{scene}.mp4"

    key = _cache_key(cell, opts, scene)
    cached = CACHE / f"{key}.mp4"
    if opts["cache"] and cached.exists():
        t0 = time.time()
        shutil.copyfile(cached, out)
        _state["last_output"] = out
        _state["cache_hits"] += 1
        if opts["display"]:
            _display_video(out, (
                f"♻️ cache replay in {time.time()-t0:.1f}s — source and "
                f"settings unchanged ({opts['resolution']} {opts['fps']}fps "
                f"{opts['preset']} crf{opts['crf']:g})"))
        return

    scene_file = WORK / f"cell_{key}.py"
    scene_file.write_text(cell)
    cmd = [diagnostics._manimgx_command(), "render", str(scene_file), scene,
           "--resolution", opts["resolution"], "--fps", str(opts["fps"]),
           "--preset", opts["preset"], "--crf", str(opts["crf"]),
           "--output", str(out)]
    env = _env()
    env.pop("MANIMGX_EXPERIMENTAL_FAST_UPDATES", None)
    if opts["fast_updates"]:
        env["MANIMGX_EXPERIMENTAL_FAST_UPDATES"] = "1"

    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env,
                          cwd=str(WORK))
    wall = time.time() - t0
    log = (proc.stdout or "") + (proc.stderr or "")
    if proc.returncode != 0 or not out.exists() or out.stat().st_size == 0:
        print(f"❌ manimgx exited with {proc.returncode} after {wall:.1f}s")
        print(log[-3000:])
        return
    _state["last_output"] = out
    _state["renders"] += 1
    if opts["cache"]:
        shutil.copyfile(out, cached)
    rendered = re.search(r"rendered in ([\d.]+) s", log)
    note = (f"✅ {scene} — {wall:.1f}s wall"
            + (f" (engine: {rendered.group(1)}s)" if rendered else "")
            + f" · {opts['resolution']} {opts['fps']}fps {opts['preset']}"
              f" crf{opts['crf']:g} · {out.stat().st_size/1048576:.1f} MB"
            + (" · fast-updates" if opts["fast_updates"] else ""))
    if opts["display"]:
        _display_video(out, note)
    else:
        print(note)


def manimgx_download(line: str) -> None:
    target = Path(line.strip()) if line.strip() else _state["last_output"]
    if not target or not Path(target).exists():
        print("no rendered MP4 yet — run a %%manimgx cell first")
        return
    try:
        from google.colab import files
        files.download(str(target))
    except Exception as error:
        print(f"browser download unavailable here ({error}); file: {target}")


def manimgx_plugins(line: str) -> None:
    parts = line.split()
    if not parts or parts[0] == "list":
        print("plugin paths:", _state["plugins"] or "(none)")
    elif parts[0] == "add" and len(parts) > 1:
        p = str(Path(parts[1]).expanduser().resolve())
        if not Path(p).exists():
            print(f"path does not exist: {p}")
            return
        if p not in _state["plugins"]:
            _state["plugins"].append(p)
        print("plugin paths:", _state["plugins"],
              "\n(note: ManimGX uses the CE-style API — ManimGL plugins "
              "are not compatible)")
    elif parts[0] == "clear":
        _state["plugins"] = []
        print("plugin paths cleared")
    else:
        print("usage: %manimgx_plugins [list | add PATH | clear]")


def manimgx_status(line: str) -> None:
    a = _state["adapter"] or {}
    print(f"adapter   : {a.get('name', '?')} / {a.get('backend', '?')} / "
          f"{a.get('device_type', '?')}")
    print(f"wheel     : manimgx {_wheel_version()} (Typst+mitex bundled — "
          f"no LaTeX install needed)")
    print(f"renders   : {_state['renders']} fresh, "
          f"{_state['cache_hits']} cache replays")
    entries = list(CACHE.glob("*.mp4")) if CACHE.exists() else []
    print(f"cache     : {len(entries)} entries, "
          f"{sum(e.stat().st_size for e in entries)/1048576:.1f} MB "
          f"in {CACHE}")
    print(f"plugins   : {_state['plugins'] or '(none)'}")
    print(f"last MP4  : {_state['last_output'] or '(none)'}")


def setup(require_gpu: bool = True, _register: bool = True):
    """Register manifests, verify the adapter, register the magics."""
    _state["adapter"] = diagnostics.check_gpu(require_gpu=require_gpu)
    WORK.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    if _register:
        ip = get_ipython()  # noqa: F821
        ip.register_magic_function(manimgx_cell, "cell", "manimgx")
        ip.register_magic_function(manimgx_download, "line", "manimgx_download")
        ip.register_magic_function(manimgx_plugins, "line", "manimgx_plugins")
        ip.register_magic_function(manimgx_status, "line", "manimgx_status")
        print("✅ %%manimgx ready — quality flags -ql/-qm/-qh/-qk, cache, "
              "inline display, %manimgx_download, %manimgx_plugins, "
              "%manimgx_status")
    return _state["adapter"]
