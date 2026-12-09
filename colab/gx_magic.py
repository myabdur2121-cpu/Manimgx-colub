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
    append (exp.)   --append — partial-scene cache: when you only ADDED
                    plays at the end of the cell, the already-rendered
                    head is fast-forwarded WITHOUT drawing (ManimGX's
                    public FrameSink draws a frame only when its pixels
                    are asked for), only the new tail is drawn and
                    encoded, and head+tail are stitched losslessly.
                    Two guards: the old cell text must still be a
                    prefix of the new cell, and a boundary frame is
                    drawn and compared against the cached video; any
                    mismatch (edited head, nondeterministic scene),
                    sounds, or a shorter scene falls back to a full
                    render. Runs in a throwaway subprocess so the
                    engine never stays resident in the kernel (a
                    resident engine slowed later CLI renders ~3x on a
                    T4). What it saves is the head's DRAWING and
                    ENCODING — Python-side state stepping still runs —
                    so gains range from ~0 on updater-heavy scenes at
                    low res (PhasedArray ql: 101.5s vs 108.6s on T4)
                    to 2x+ on draw-bound scenes at high res (96x96
                    Surface 4K60: 13.9s vs 27.2s on T4). For scenes
                    that render in a few seconds, a full render is
                    faster than the ~1s subprocess overhead.
    warm worker     %manimgx_warm on — a persistent subprocess keeps the
                    wgpu device and pipeline caches hot: on a T4 a small
                    scene re-renders in 0.03-0.45 s warm vs ~0.9 s via a
                    fresh CLI process (first warm render pays ~2 s init).
                    Output verified bit-identical to the CLI (framemd5).
                    Auto-restarts when the fast-updates flag or plugin
                    paths change; crashes fall back to the CLI. The
                    worker lives outside the kernel, so the notebook
                    process never holds the GPU.
    NOT covered     pretty error reports — those live inside manimgl's
                    render loop and have no ManimGX equivalent yet.
                    NVENC encoding was measured and REJECTED: piping raw
                    4K RGBA to ffmpeg costs more than it saves (34 s vs
                    21.8 s native x264 on T4); zero-copy NVENC needs
                    engine support.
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
from gx_fonts import FAMILIES as font_families  # noqa: E402,F401
from gx_fonts import install_fonts  # noqa: E402,F401

WORK = Path("/content/manimgx_magic")
CACHE = WORK / "cache"
QUALITY = {
    "-ql": ("854x480", 15),
    "-qm": ("1280x720", 30),
    "-qh": ("1920x1080", 60),
    "-qp": ("2560x1440", 60),
    "-qk": ("3840x2160", 60),
    # 9:16 vertical (Shorts / Reels), same ladder as manimgl-colab
    "-sql": ("480x854", 15),
    "-sqm": ("720x1280", 30),
    "-sqh": ("1080x1920", 60),
    "-sqk": ("2160x3840", 60),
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



_GX_LAUNCHER = """#!/usr/bin/env python3
\"\"\"manimgx launcher installed by gx_magic: `render` gets the ManimCE-style
experience (per-animation progress bars, trimmed error panels); every other
subcommand — and `render --classic` — is the original CLI, untouched.\"\"\"
import sys
sys.path.insert(0, {colab_dir!r})
argv = sys.argv[1:]
if argv and argv[0] == "render" and "--classic" not in argv:
    import gx_shell
    sys.exit(gx_shell.main(argv[1:]))
if argv and argv[0] == "render":
    argv = [a for a in argv if a != "--classic"]
    sys.argv = [sys.argv[0], "render"] + argv[1:]
from manimgx.cli import main
sys.exit(main())
"""


def _install_shell_command(quiet: bool = False):
    """Put the CE-style `manimgx` launcher on PATH (original CLI kept
    reachable: every non-render subcommand, and `render --classic`)."""
    import stat
    colab_dir = str(Path(__file__).resolve().parent)
    script = _GX_LAUNCHER.format(colab_dir=colab_dir)
    for directory in ("/usr/local/bin", str(Path.home() / ".local/bin")):
        target = Path(directory) / "manimgx"
        try:
            Path(directory).mkdir(parents=True, exist_ok=True)
            target.write_text(script)
            target.chmod(target.stat().st_mode | stat.S_IEXEC
                         | stat.S_IXGRP | stat.S_IXOTH)
        except OSError:
            continue
        return target
    if not quiet:
        print("⚠️ could not place the manimgx launcher on PATH")
    return None


class _ProgressCard:
    """Live progress readout while a render runs: a notebook display handle
    updated in place (green bar, frames, it/s, ETA), or carriage-return
    stdout lines outside a notebook."""

    def __init__(self, scene: str, opts: dict) -> None:
        self.scene = scene
        self.res = opts["resolution"]
        self.fps = opts["fps"]
        self.total = None
        self.t0 = time.time()
        self.handle = None
        try:
            from IPython import get_ipython
            from IPython.display import HTML, display
            if get_ipython() is not None:
                self.handle = display(HTML(self._html(0)), display_id=True)
        except Exception:
            self.handle = None

    def _text(self, done: int) -> str:
        elapsed = time.time() - self.t0
        ips = done / elapsed if elapsed > 0 else 0.0
        if self.total:
            pct = min(100, round(100 * done / self.total))
            eta = (self.total - done) / ips if ips > 0 else 0.0
            frames = f"{done}/{self.total} frames ({pct}%)"
            eta_txt = f" · ETA {int(eta // 60):02d}:{int(eta % 60):02d}"
        else:
            frames = f"{done} frames"
            eta_txt = ""
        return (f"▶ {self.scene} · {self.res} {self.fps}fps · "
                f"{frames} · {ips:.1f} it/s{eta_txt} · "
                f"elapsed {elapsed:.1f}s")

    def _html(self, done: int) -> str:
        bar = ""
        if self.total:
            pct = min(100.0, 100.0 * done / max(1, self.total))
            bar = ("<div style='background:#8884;border-radius:4px;height:6px;"
                   "margin-top:4px;max-width:560px'>"
                   f"<div style='width:{pct:.1f}%;height:6px;border-radius:4px;"
                   "background:#4caf50'></div></div>")
        return ("<div style='font-family:monospace;font-size:13px'>"
                + self._text(done) + bar + "</div>")

    def update(self, done: int) -> None:
        if self.handle is not None:
            try:
                from IPython.display import HTML
                self.handle.update(HTML(self._html(done)))
                return
            except Exception:
                pass
        print("\r" + self._text(done), end="", flush=True)

    def close(self) -> None:
        if self.handle is not None:
            try:
                from IPython.display import HTML
                self.handle.update(HTML(""))
                return
            except Exception:
                pass
        print("\r" + " " * 110 + "\r", end="", flush=True)


# The progress render runs in a SUBPROCESS for the same reason as --append:
# the engine must not stay resident in the kernel. The driver first counts
# the frames without drawing anything (a dry pass costs ~0.01 s), then
# renders for real with a no-pixel frame sink (measured zero overhead)
# whose ticks feed the live progress card.
_PROGRESS_RUNNER = r"""
import json, sys, time
job = json.load(open(sys.argv[1]))
import manimgx as m
m.config.pixel_width = job["w"]
m.config.pixel_height = job["h"]
m.config.frame_rate = job["fps"]
sys.path.insert(0, job["colab_dir"])
import gx_shell
def _user_fail(error):
    print(json.dumps({"ok": False, "user_error":
        gx_shell.user_error_from_exception(error, job["cell"])}), flush=True)
    sys.exit(3)
ns = {"__name__": "manimgx_progress"}
try:
    exec(compile(open(job["cell"]).read(), job["cell"], "exec"), ns)
    cls = ns[job["scene"]]
except BaseException as error:
    _user_fail(error)
total = None
schedule = []
def _plan(play, anims):
    schedule.append([play.index, float(play.start), float(play.end),
                     gx_shell._play_label(play.index, anims)])
try:
    total = cls().render(None, plays=_plan).frame_count
except BaseException as error:
    _user_fail(error)
if not schedule:
    print(json.dumps({"static": True}), flush=True)
    sys.exit(0)
print(json.dumps({"total": total, "schedule": schedule}), flush=True)
last = [0.0]
seen = [0]
def sink(fr):
    seen[0] = fr.index + fr.repeat
    now = time.time()
    if now - last[0] >= 0.25:
        last[0] = now
        print(json.dumps({"done": seen[0]}), flush=True)
t0 = time.time()
try:
    cls().render(video=job["out"], preset=job["preset"], crf=job["crf"],
                 frames=sink)
except BaseException as error:
    _user_fail(error)
print(json.dumps({"ok": True, "seconds": round(time.time() - t0, 2),
                  "frames": seen[0]}), flush=True)
"""


_IMAGE_RUNNER = r"""
import json, sys, time
job = json.load(open(sys.argv[1]))
import manimgx as m
m.config.pixel_width = job["w"]
m.config.pixel_height = job["h"]
m.config.frame_rate = job["fps"]
sys.path.insert(0, job["colab_dir"])
import gx_shell
def _user_fail(error):
    print(json.dumps({"ok": False, "user_error":
        gx_shell.user_error_from_exception(error, job["cell"])}), flush=True)
    sys.exit(3)
ns = {"__name__": "manimgx_image"}
try:
    exec(compile(open(job["cell"]).read(), job["cell"], "exec"), ns)
    cls = ns[job["scene"]]
except BaseException as error:
    _user_fail(error)
try:
    total = cls().render(None).frame_count
except BaseException as error:
    _user_fail(error)
grabbed = []
def grab(frame):
    if frame.index + frame.repeat >= total:
        grabbed.append(frame.pixels())
t0 = time.time()
try:
    cls().render(None, frames=grab)
except BaseException as error:
    _user_fail(error)
from PIL import Image
Image.frombytes("RGBA", (job["w"], job["h"]), grabbed[-1]).save(job["out"])
print(json.dumps({"ok": True, "seconds": round(time.time() - t0, 2)}),
      flush=True)
"""


def _image_render(scene_file, scene, opts, out, env):
    """Last-frame PNG through a cold subprocess (ManimGL's -s).
    Returns (ok, note-or-user_error-dict)."""
    w, h = (int(v) for v in opts["resolution"].split("x"))
    job = {"cell": str(scene_file), "scene": scene, "out": str(out),
           "w": w, "h": h, "fps": opts["fps"],
           "colab_dir": str(Path(__file__).resolve().parent)}
    runner = WORK / "image_runner.py"
    runner.write_text(_IMAGE_RUNNER)
    job_file = WORK / ("imgjob_" + hashlib.sha1(
        scene.encode()).hexdigest()[:8] + ".json")
    job_file.write_text(json.dumps(job))
    proc = subprocess.run([sys.executable, str(runner), str(job_file)],
                          env=env, cwd=str(WORK), capture_output=True,
                          text=True)
    result = None
    for line in (proc.stdout or "").splitlines():
        try:
            result = json.loads(line.strip())
        except ValueError:
            continue
    if result is not None and result.get("user_error"):
        return False, result["user_error"]
    if (result is None or not result.get("ok") or not out.exists()
            or out.stat().st_size == 0):
        return False, (proc.stderr or "")[-1500:] or "no output"
    return True, f"engine: {result['seconds']}s"


_STATIC_TIP = ("💡 Static scene (no animations) — add self.play(...) or "
               "self.wait(2) for a video.")


def _image_flow(cell, scene, opts, key, tip: str = "") -> None:
    """Render the scene's last frame to PNG and show it: the -s path,
    and the automatic fallback for play-less static scenes."""
    out = WORK / f"{scene}.png"
    cached = CACHE / f"{key}.png"
    scene_file = WORK / f"cell_{key}.py"
    scene_file.write_text(cell)
    env = _env()
    t0 = time.time()
    ok, note = _image_render(scene_file, scene, opts, out, env)
    wall = time.time() - t0
    if ok:
        _state["last_output"] = out
        _state["renders"] += 1
        if opts["cache"]:
            shutil.copyfile(out, cached)
        msg = (f"🖼️ {scene} — last frame in {wall:.1f}s ({note}) · "
               f"{opts['resolution']} PNG · "
               f"{out.stat().st_size/1048576:.2f} MB")
        if opts["display"]:
            _display_image(out, msg if not _quiet(opts) else "")
        elif not _quiet(opts):
            print(msg)
        if tip:
            print(tip)   # a warning: shown even at -v WARNING
        return
    if isinstance(note, dict):   # the user's scene code raised
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import gx_shell
        gx_shell.print_user_error(note)
        return
    print(f"❌ image render failed after {wall:.1f}s: " + str(note)[:1500])


def _quiet(opts) -> bool:
    """CE semantics: at -v WARNING and above the info lines go silent."""
    levels = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
    return levels.index(opts.get("verbosity", "INFO")) >= levels.index(
        "WARNING")


def _make_progress(scene, opts, total, schedule):
    """CE-style per-animation tqdm bars when the schedule is known
    (ManimCE scene.py semantics, leave=True so the lines persist in the
    cell output); the one-line card otherwise."""
    if schedule:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import gx_shell
        return gx_shell._AnimationBars(
            [tuple(item) for item in schedule], opts["fps"], total,
            mode=opts.get("progress_bar", "display"))
    card = _ProgressCard(scene, opts)
    card.total = total
    return card


def _progress_render(scene_file, scene, opts, out, env):
    """Cold render through the Python API with a live progress bar.
    Returns (ok, note); on failure the caller falls back to the CLI."""
    w, h = (int(v) for v in opts["resolution"].split("x"))
    job = {"cell": str(scene_file), "scene": scene, "out": str(out),
           "w": w, "h": h, "fps": opts["fps"], "preset": opts["preset"],
           "crf": opts["crf"],
           "colab_dir": str(Path(__file__).resolve().parent)}
    runner = WORK / "progress_runner.py"
    runner.write_text(_PROGRESS_RUNNER)
    job_file = WORK / ("job_" + hashlib.sha1(
        scene.encode()).hexdigest()[:8] + ".json")
    job_file.write_text(json.dumps(job))
    bars = None
    proc = subprocess.Popen([sys.executable, str(runner), str(job_file)],
                            env=env, cwd=str(WORK), stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)
    result = None
    for line in proc.stdout:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        if msg.get("total"):
            bars = _make_progress(scene, opts, msg["total"],
                                  msg.get("schedule"))
        elif "done" in msg and bars is not None:
            bars.update(msg["done"])
        elif "static" in msg:
            result = msg
            break
        elif "ok" in msg:
            result = msg
    stderr_tail = (proc.stderr.read() or "")[-1500:]
    proc.wait()
    if bars is not None:
        bars.close()
    if result is not None and result.get("static"):
        return False, "__static__"
    if result is not None and result.get("user_error"):
        return False, result["user_error"]
    if (result is None or not result.get("ok") or not out.exists()
            or out.stat().st_size == 0):
        return False, (result or {}).get("error") or stderr_tail or "no output"
    return True, f"engine: {result['seconds']}s"


def _parse_line(line: str) -> dict:
    opts = {"resolution": "1280x720", "fps": 30, "preset": "ultrafast",
            "crf": 23.0, "fast_updates": False, "cache": True,
            "display": True, "cpu": False, "scene": None, "append": False,
            "verbosity": "INFO", "progress_bar": "display",
            "image": False, "display_width": None, "display_height": None}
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
        elif t == "--append":
            opts["append"] = True
        elif t == "--no-display":
            opts["display"] = False
        elif t in ("-v", "--verbosity"):
            i += 1
            level = tokens[i].upper()
            if level not in ("DEBUG", "INFO", "WARNING", "ERROR",
                             "CRITICAL"):
                raise ValueError(f"unknown verbosity {tokens[i]!r}")
            opts["verbosity"] = level
        elif t in ("--progress_bar", "--progress-bar"):
            i += 1
            mode = tokens[i].lower()
            if mode not in ("display", "leave", "none"):
                raise ValueError(f"unknown progress_bar {tokens[i]!r}")
            opts["progress_bar"] = mode
        elif t in ("-s", "--image"):
            opts["image"] = True
        elif t in ("--display-width", "--display_width"):
            i += 1
            opts["display_width"] = int(tokens[i])
        elif t in ("--display-height", "--display_height"):
            i += 1
            opts["display_height"] = int(tokens[i])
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
        "image": opts.get("image", False),
        "wheel": _wheel_version(), "v": 2,
    }, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:24]


def _display_style() -> str:
    """CSS for the notebook player: --display-width / --display-height
    fix one side (the other follows the aspect ratio); default is the
    old max-width behaviour. Never touches the rendered file."""
    w, h = _state.get("display_size") or (None, None)
    if w and h:
        return f"width:{w}px;height:{h}px;"
    if w:
        return f"width:{w}px;"
    if h:
        return f"height:{h}px;"
    return "max-width:640px;"


def _display_image(path: Path, note: str) -> None:
    from IPython.display import HTML, display
    data = base64.b64encode(path.read_bytes()).decode()
    display(HTML(
        f'<div style="font:12px monospace; margin:4px 0;">{note}</div>'
        f'<img style="{_display_style()}" '
        f'src="data:image/png;base64,{data}"/>'))


def _display_video(path: Path, note: str) -> None:
    from IPython.display import HTML, display
    if path.suffix == ".png":
        _display_image(path, note)
        return
    size = path.stat().st_size
    if size <= 25 * 1024 * 1024:
        data = base64.b64encode(path.read_bytes()).decode()
        display(HTML(
            f'<div style="font:12px monospace; margin:4px 0;">{note}</div>'
            f'<video controls style="{_display_style()}" '
            f'src="data:video/mp4;base64,{data}"></video>'))
    else:
        display(HTML(
            f'<div style="font:12px monospace; margin:4px 0;">{note} — '
            f'{size/1048576:.1f} MB is too large to embed; file at '
            f'<b>{path}</b> (use %manimgx_download)</div>'))


# ── experimental partial-cache append ─────────────────────────────────────
def _ffprobe_duration(path: Path) -> float | None:
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "json", str(path)], capture_output=True, text=True).stdout
        return float(json.loads(out)["format"]["duration"])
    except Exception:
        return None


def _lineage_key(opts: dict, scene: str) -> str:
    """Cache key WITHOUT the source: ties successive edits of one scene."""
    payload = json.dumps({
        "scene": scene, "res": opts["resolution"], "fps": opts["fps"],
        "preset": opts["preset"], "crf": opts["crf"],
        "fast": opts["fast_updates"], "plugins": _state["plugins"],
        "wheel": _wheel_version(), "v": 1,
    }, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:24]


def _update_lineage(opts: dict, scene: str, key: str, video: Path,
                    source: str) -> None:
    dur = _ffprobe_duration(video)
    if dur is None:
        return
    meta = {"key": key, "duration": dur,
            "frames": round(dur * opts["fps"]), "src": source}
    (CACHE / f"lineage_{_lineage_key(opts, scene)}.json").write_text(
        json.dumps(meta))



def _worker_python() -> str:
    """The interpreter that has manimgx installed: beside the CLI if it
    lives in the dedicated venv, else this kernel's interpreter."""
    from pathlib import Path as _P
    try:
        py = _P(diagnostics._manimgx_command()).parent / "python"
        if py.exists():
            return str(py)
    except SystemExit:
        pass
    return sys.executable


# The append render runs in a SUBPROCESS: the engine would otherwise stay
# resident in the notebook kernel, hold the GPU, and slow every later CLI
# render (measured ~3x on a T4). A child process releases everything on exit.
_APPEND_RUNNER = r'''
import json, subprocess, sys
job = json.load(open(sys.argv[1]))
w, h, fps = job["w"], job["h"], job["fps"]
boundary = job["boundary"]

import manimgx as m
from manimgx.rendering import film as film_mod
m.config.pixel_width = w
m.config.pixel_height = h
m.config.frame_rate = fps

ns = {"__name__": "manimgx_append"}
exec(compile(open(job["cell"]).read(), "<%%manimgx --append>", "exec"), ns)
scene_cls = ns[job["scene"]]

guard_ref = None
if boundary > 0:
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-sseof", "-0.5", "-i", job["prev"],
         "-f", "rawvideo", "-pix_fmt", "rgba", "-"], capture_output=True).stdout
    need = w * h * 4
    guard_ref = raw[-need:] if len(raw) >= need else None

enc = subprocess.Popen(
    ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
     "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
     "-c:v", "libx264", "-preset", job["preset"], "-crf", str(job["crf"]),
     "-pix_fmt", "yuv420p", "-video_track_timescale", str(fps), job["tail"]],
    stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

class Abort(film_mod.Cut):
    pass

stats = {"tail": 0}
fail = [""]

def mad(a, b):
    import numpy as np
    x = np.frombuffer(a, dtype=np.uint8).astype(np.int16)
    y = np.frombuffer(b, dtype=np.uint8).astype(np.int16)
    return float(np.abs(x - y).mean())

def sink(fr):
    end = fr.index + fr.repeat
    if end <= boundary - 1:
        return                      # head: never drawn
    px = None
    if guard_ref is not None and fr.index <= boundary - 1 < end:
        px = fr.pixels()
        if mad(px, guard_ref) > 4.0:
            fail[0] = ("boundary frame differs from the cached video — the "
                       "head changed or the scene is nondeterministic")
            raise Abort()
    copies = end - max(fr.index, boundary)
    if copies > 0:
        if px is None:
            px = fr.pixels()
        for _ in range(copies):
            enc.stdin.write(px)
        stats["tail"] += copies

def done(ok, reason=""):
    print(json.dumps({"ok": ok, "reason": reason, "tail": stats["tail"]}))
    sys.exit(0)

try:
    film = scene_cls().render(video=None, frames=sink)
except film_mod.Cut:
    enc.stdin.close(); enc.wait()
    done(False, fail[0] or "render cut early")
except Exception as error:
    enc.stdin.close(); enc.wait()
    done(False, f"append render failed: {error}")
enc.stdin.close(); enc.wait()

has_sound = False
try:
    clips = getattr(film, "clips", None)
    if clips:
        has_sound = True
    else:
        snd = getattr(film, "soundtrack", None)
        if callable(snd):
            snd = snd()
        has_sound = snd is not None
except Exception:
    has_sound = False
if has_sound:
    done(False, "scene has sounds — append mode cannot mix audio")
if stats["tail"] == 0:
    done(False, "no frames beyond the cached video — the scene got "
                "shorter, not longer")
if enc.returncode != 0:
    done(False, "tail encode failed (is ffmpeg available?)")
done(True)
'''


def _append_render(cell: str, scene: str, opts: dict, prev_video: Path,
                   boundary: int, out: Path) -> tuple[bool, str]:
    """Fast-forward the head without drawing, draw+encode only the tail in a
    throwaway subprocess, stitch prev_video + tail. Returns (ok, note); on
    (False, reason) the caller should fall back to a full render."""
    w, h = (int(v) for v in opts["resolution"].split("x"))
    fps = opts["fps"]
    tail = out.with_suffix(".tail.mp4")
    cell_file = WORK / "append_cell.py"
    cell_file.write_text(cell)
    runner = WORK / "append_runner.py"
    runner.write_text(_APPEND_RUNNER)
    job = WORK / "append_job.json"
    job.write_text(json.dumps({
        "w": w, "h": h, "fps": fps, "boundary": boundary,
        "cell": str(cell_file), "scene": scene, "prev": str(prev_video),
        "tail": str(tail), "preset": opts["preset"], "crf": opts["crf"]}))

    env = _env()
    env.pop("MANIMGX_EXPERIMENTAL_FAST_UPDATES", None)
    if opts["fast_updates"]:
        env["MANIMGX_EXPERIMENTAL_FAST_UPDATES"] = "1"

    proc = subprocess.run([_worker_python(), str(runner), str(job)],
                          capture_output=True, text=True, env=env,
                          cwd=str(WORK))
    tail_cleanup = lambda: tail.unlink(missing_ok=True)  # noqa: E731
    try:
        result = json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception:
        tail_cleanup()
        return False, (f"append subprocess failed "
                       f"({(proc.stderr or proc.stdout or '')[-300:]})")
    if not result["ok"]:
        tail_cleanup()
        return False, result["reason"]
    if not tail.exists() or tail.stat().st_size == 0:
        tail_cleanup()
        return False, "tail encode produced no file"

    lst = out.with_suffix(".concat.txt")
    lst.write_text(f"file '{prev_video}'\nfile '{tail}'\n")
    cat = subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0",
         "-i", str(lst), "-c", "copy", str(out)], capture_output=True)
    lst.unlink(missing_ok=True)
    tail_cleanup()
    if cat.returncode != 0 or not out.exists() or out.stat().st_size == 0:
        return False, "concat failed"
    return True, (f"head {boundary}f fast-forwarded (not drawn), "
                  f"tail {result['tail']}f drawn")


# ── warm resident worker ──────────────────────────────────────────────────
# One persistent subprocess keeps the wgpu device and pipeline caches hot:
# measured on a T4, a small scene re-renders in 0.03-0.45 s warm vs ~0.9 s
# through a fresh CLI process (first warm render pays ~1.8 s engine init).
# Output verified bit-identical to the CLI (framemd5). The worker is its own
# process, so the notebook kernel never holds the GPU.
_WARM_WORKER = r'''
import json, sys, time
import manimgx as m

def _label(index, anims):
    anims = list(anims)
    if len(anims) == 1 and type(anims[0]).__name__ == "Wait":
        return f"Waiting {index}"
    if not anims:
        return f"Waiting {index}"
    first = anims[0]
    kind = type(first).__name__
    target = type(getattr(first, "mobject", None)).__name__
    label = f"{kind}({target})" if target != "NoneType" else kind
    return (f"Animation {index}: {label}"
            + (", etc." if len(anims) > 1 else ""))

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    try:
        job = json.loads(line)
        m.config.pixel_width = job["w"]
        m.config.pixel_height = job["h"]
        m.config.frame_rate = job["fps"]
        ns = {"__name__": "manimgx_warm"}
        exec(compile(job["src"], "<%%manimgx warm>", "exec"), ns)
        total = None
        schedule = []
        def _plan(play, anims):
            schedule.append([play.index, float(play.start),
                             float(play.end), _label(play.index, anims)])
        try:
            total = ns[job["scene"]]().render(None, plays=_plan).frame_count
        except Exception:
            schedule = []
        if total is not None and not schedule:
            print(json.dumps({"ok": False, "error": "__static__"}),
                  flush=True)
            continue
        print(json.dumps({"total": total, "schedule": schedule}),
              flush=True)
        last = [0.0]
        seen = [0]
        def sink(fr):
            seen[0] = fr.index + fr.repeat
            now = time.time()
            if now - last[0] >= 0.25:
                last[0] = now
                print(json.dumps({"prog": seen[0]}), flush=True)
        t0 = time.time()
        ns[job["scene"]]().render(video=job["out"], preset=job["preset"],
                                  crf=job["crf"], frames=sink)
        print(json.dumps({"ok": True, "seconds": round(time.time() - t0, 3)}),
              flush=True)
    except Exception as error:
        print(json.dumps({"ok": False, "error": f"{type(error).__name__}: "
                                                f"{error}"[:500]}), flush=True)
'''


def _warm_stop() -> None:
    proc = _state.get("warm")
    if proc is not None:
        try:
            proc.stdin.close()
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
    _state["warm"] = None


def _warm_start(fast_updates: bool) -> None:
    _warm_stop()
    WORK.mkdir(parents=True, exist_ok=True)
    worker = WORK / "warm_worker.py"
    worker.write_text(_WARM_WORKER)
    env = _env()
    env.pop("MANIMGX_EXPERIMENTAL_FAST_UPDATES", None)
    if fast_updates:
        env["MANIMGX_EXPERIMENTAL_FAST_UPDATES"] = "1"
    _state["warm"] = subprocess.Popen(
        [_worker_python(), str(worker)], stdin=subprocess.PIPE,
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        text=True, bufsize=1, env=env, cwd=str(WORK))
    _state["warm_fast"] = fast_updates
    _state["warm_served"] = 0


def _warm_render(cell: str, scene: str, opts: dict,
                 out: Path) -> tuple[bool, str]:
    """Render through the resident worker. (ok, note-or-error)."""
    if opts["fast_updates"] != _state.get("warm_fast"):
        print("♨️ restarting warm worker (fast-updates flag changed)")
        _warm_start(opts["fast_updates"])
    proc = _state["warm"]
    w, h = (int(v) for v in opts["resolution"].split("x"))
    job = json.dumps({"src": cell, "scene": scene, "w": w, "h": h,
                      "fps": opts["fps"], "preset": opts["preset"],
                      "crf": opts["crf"], "out": str(out)})
    bars = None
    try:
        proc.stdin.write(job + "\n")
        proc.stdin.flush()
        result = None
        while True:
            reply = proc.stdout.readline()
            if not reply:
                raise RuntimeError("worker exited")
            msg = json.loads(reply)
            if msg.get("total"):
                bars = _make_progress(scene, opts, msg["total"],
                                      msg.get("schedule"))
            elif "prog" in msg and bars is not None:
                bars.update(msg["prog"])
            elif "ok" in msg:
                result = msg
                break
        if bars is not None:
            bars.close()
    except Exception as error:
        if bars is not None:
            bars.close()
        _warm_stop()
        return False, f"warm worker failed ({error}) — falling back to CLI"
    if result.get("error") == "__static__":
        return False, "__static__"
    if not result.get("ok"):
        return False, f"warm render error: {result.get('error')}"
    _state["warm_served"] = _state.get("warm_served", 0) + 1
    return True, f"engine: {result['seconds']}s warm"


def manimgx_warm(line: str) -> None:
    arg = line.strip().split()
    cmd = arg[0] if arg else "status"
    if cmd == "on":
        _warm_start("--fast-updates" in arg)
        print("♨️ warm worker started — first render pays ~2 s engine "
              "init, then small renders are near-instant (T4: 0.03-0.45 s "
              "vs ~0.9 s cold; output verified bit-identical to the CLI). "
              "%manimgx_warm off to stop.")
    elif cmd == "off":
        _warm_stop()
        print("warm worker stopped")
    elif cmd == "status":
        proc = _state.get("warm")
        alive = proc is not None and proc.poll() is None
        print(f"warm worker: {'running' if alive else 'off'}"
              + (f", served {_state.get('warm_served', 0)} renders, "
                 f"fast-updates={'on' if _state.get('warm_fast') else 'off'}"
                 if alive else ""))
    else:
        print("usage: %manimgx_warm [on [--fast-updates] | off | status]")


def manimgx_cell(line: str, cell: str) -> None:
    opts = _parse_line(line)
    scene = _find_scene(cell, opts["scene"])
    if _state["adapter"] is None:
        setup(require_gpu=not opts["cpu"], _register=False)
    WORK.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    _state["display_size"] = (opts["display_width"], opts["display_height"])
    ext = "png" if opts["image"] else "mp4"
    out = WORK / f"{scene}.{ext}"

    key = _cache_key(cell, opts, scene)
    cached = CACHE / f"{key}.{ext}"
    if opts["cache"] and not opts["image"]:
        cached_png = CACHE / f"{key}.png"
        if cached_png.exists() and not cached.exists():
            # this cell proved static earlier — replay its PNG
            out = WORK / f"{scene}.png"
            shutil.copyfile(cached_png, out)
            _state["last_output"] = out
            _state["cache_hits"] += 1
            note = ("" if _quiet(opts) else
                    "♻️ cache replay — static scene PNG (source and "
                    "settings unchanged)")
            if opts["display"]:
                _display_image(out, note)
            elif note:
                print(note)
            print(_STATIC_TIP)
            return
    if opts["cache"] and cached.exists():
        t0 = time.time()
        shutil.copyfile(cached, out)
        _state["last_output"] = out
        _state["cache_hits"] += 1
        if opts["display"]:
            _display_video(out, "" if _quiet(opts) else (
                f"♻️ cache replay in {time.time()-t0:.1f}s — source and "
                f"settings unchanged ({opts['resolution']} {opts['fps']}fps "
                f"{opts['preset']} crf{opts['crf']:g})"))
        return

    if opts["image"]:
        _image_flow(cell, scene, opts, key)
        return

    if opts["append"]:
        lineage_file = CACHE / f"lineage_{_lineage_key(opts, scene)}.json"
        prev = None
        prefix_fail = None
        if lineage_file.exists():
            meta = json.loads(lineage_file.read_text())
            candidate = CACHE / f"{meta['key']}.mp4"
            if candidate.exists():
                old_src = meta.get("src", "").rstrip()
                if old_src and cell.startswith(old_src):
                    prev = (candidate, meta["frames"])
                else:
                    prefix_fail = (
                        "the cell is not an append-only edit of the cached "
                        "one (the old cell text must remain unchanged at "
                        "the top)")
        if prev is None:
            print("⚠️ --append: "
                  + (prefix_fail or "no cached render of this scene with "
                     "these settings yet") + " — doing a full render")
        else:
            t0 = time.time()
            ok, note = _append_render(cell, scene, opts, prev[0], prev[1], out)
            wall = time.time() - t0
            if ok:
                _state["last_output"] = out
                _state["renders"] += 1
                if opts["cache"]:
                    shutil.copyfile(out, cached)
                    _update_lineage(opts, scene, key, out, cell)
                msg = (f"🧩 {scene} — append in {wall:.1f}s · {note} · "
                       f"{opts['resolution']} {opts['fps']}fps · "
                       f"{out.stat().st_size/1048576:.1f} MB (experimental)")
                if opts["display"]:
                    _display_video(out, msg if not _quiet(opts) else "")
                elif not _quiet(opts):
                    print(msg)
                return
            print(f"⚠️ --append fell back to a full render ({wall:.1f}s "
                  f"spent): {note}")

    warm_proc = _state.get("warm")
    if warm_proc is not None and warm_proc.poll() is None:
        t0 = time.time()
        ok, note = _warm_render(cell, scene, opts, out)
        wall = time.time() - t0
        if ok and out.exists() and out.stat().st_size > 0:
            _state["last_output"] = out
            _state["renders"] += 1
            if opts["cache"]:
                shutil.copyfile(out, cached)
                _update_lineage(opts, scene, key, out, cell)
            msg = (f"♨️ {scene} — {wall:.1f}s wall ({note}) · "
                   f"{opts['resolution']} {opts['fps']}fps {opts['preset']} "
                   f"crf{opts['crf']:g} · {out.stat().st_size/1048576:.1f} MB")
            if opts["display"]:
                _display_video(out, msg if not _quiet(opts) else "")
            elif not _quiet(opts):
                print(msg)
            return
        if note == "__static__":
            _image_flow(cell, scene, opts, key, tip=_STATIC_TIP)
            return
        print(f"⚠️ {note}")

    scene_file = WORK / f"cell_{key}.py"
    scene_file.write_text(cell)
    env = _env()
    env.pop("MANIMGX_EXPERIMENTAL_FAST_UPDATES", None)
    if opts["fast_updates"]:
        env["MANIMGX_EXPERIMENTAL_FAST_UPDATES"] = "1"

    t0 = time.time()
    ok, note = _progress_render(scene_file, scene, opts, out, env)
    wall = time.time() - t0
    if ok:
        _state["last_output"] = out
        _state["renders"] += 1
        if opts["cache"]:
            shutil.copyfile(out, cached)
            _update_lineage(opts, scene, key, out, cell)
        msg = (f"✅ {scene} — {wall:.1f}s wall ({note}) · "
               f"{opts['resolution']} {opts['fps']}fps {opts['preset']} "
               f"crf{opts['crf']:g} · {out.stat().st_size/1048576:.1f} MB"
               + (" · fast-updates" if opts["fast_updates"] else ""))
        if opts["display"]:
            _display_video(out, msg if not _quiet(opts) else "")
        elif not _quiet(opts):
            print(msg)
        return
    if note == "__static__":
        _image_flow(cell, scene, opts, key, tip=_STATIC_TIP)
        return
    if isinstance(note, dict):   # the user's scene code raised
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import gx_shell
        gx_shell.print_user_error(note)
        return
    print("⚠️ progress render failed — falling back to the CLI: "
          + str(note)[:300])

    cmd = [diagnostics._manimgx_command(), "render", str(scene_file), scene,
           "--resolution", opts["resolution"], "--fps", str(opts["fps"]),
           "--preset", opts["preset"], "--crf", str(opts["crf"]),
           "--output", str(out)]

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
        _update_lineage(opts, scene, key, out, cell)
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
        if _state.get("warm") is not None:
            print("♨️ restarting warm worker to pick up the plugin path")
            _warm_start(bool(_state.get("warm_fast")))
    elif parts[0] == "clear":
        _state["plugins"] = []
        print("plugin paths cleared")
        if _state.get("warm") is not None:
            print("♨️ restarting warm worker")
            _warm_start(bool(_state.get("warm_fast")))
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
    proc = _state.get("warm")
    alive = proc is not None and proc.poll() is None
    print(f"warm      : {'running (%d served)' % _state.get('warm_served', 0) if alive else 'off'}")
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
        ip.register_magic_function(manimgx_warm, "line", "manimgx_warm")
        env_shell = _env()
        for key_ in ("VK_DRIVER_FILES", "VK_ICD_FILENAMES",
                     "__EGL_VENDOR_LIBRARY_FILENAMES", "LD_LIBRARY_PATH"):
            os.environ[key_] = env_shell[key_]
        launcher = _install_shell_command()
        print("✅ %%manimgx ready — quality flags -ql/-qm/-qh/-qk, live "
              "progress bar, CE-style errors, cache, inline display, "
              "%manimgx_download, %manimgx_plugins, %manimgx_status, "
              "%manimgx_warm")
        if launcher is not None:
            print("🖥️ shell command ready: !manimgx render scene.py Scene "
                  "(CE-style bars; --classic for the original renderer)")
    return _state["adapter"]
