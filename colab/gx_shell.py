"""ManimCE-style shell renderer for ManimGX.

``manimgx render`` (via the launcher that gx_magic.setup() installs) comes
here: the same engine, but with the ManimCE command-line experience —

* one tqdm progress bar per animation, labelled like CE:
  ``Animation 2: Rotate(Square): 64%|██████▍   | 115/180``
* CE-style error panels: the traceback is cut down to YOUR scene code and
  the failing line is shown highlighted in context (rich, with a plain
  fallback), instead of a 30-frame engine traceback.

The original CLI stays available: every other subcommand is delegated
untouched, and ``manimgx render --classic`` reaches the original renderer.

Implementation notes (measured, not guessed):
* a dry pass — ``Scene.render(None, plays=hook)`` — draws nothing, costs
  ~0.01 s, and yields the exact play schedule (start/end seconds, animation
  class and target names) plus the total frame count;
* the real render then uses a no-pixel FrameSink (zero overhead measured)
  whose ticks advance the per-animation bars.
"""

from __future__ import annotations

import argparse
import linecache
import os
import sys
import traceback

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


# --------------------------------------------------------------------------
# ManimCE-style error panels
# --------------------------------------------------------------------------

def user_error_from_exception(error: BaseException,
                              scene_path: str) -> dict:
    """Serialize an exception, keeping only frames in the user's file."""
    frames = []
    for frame in traceback.extract_tb(error.__traceback__):
        if os.path.abspath(frame.filename) == os.path.abspath(scene_path):
            frames.append({"file": frame.filename, "line": frame.lineno,
                           "func": frame.name})
    return {"type": type(error).__name__, "message": str(error),
            "frames": frames, "scene_path": scene_path,
            "full": "".join(traceback.format_exception(error))[-3000:]}


def print_user_error(err: dict) -> None:
    """Render the CE-style panel for a serialized user error."""
    frames = err.get("frames") or []
    try:
        from rich.console import Console, Group
        from rich.panel import Panel
        from rich.syntax import Syntax
        from rich.text import Text
    except ImportError:
        _print_user_error_plain(err)
        return

    console = Console(stderr=False)
    parts = []
    for frame in frames:
        path, lineno = frame["file"], frame["line"]
        first = max(1, lineno - 2)
        code = "".join(linecache.getline(path, n)
                       for n in range(first, lineno + 3)).rstrip("\n")
        parts.append(Text(f"{os.path.basename(path)}:{lineno} in "
                          f"{frame['func']}", style="bold"))
        if code:
            parts.append(Syntax(code, "python", line_numbers=True,
                                start_line=first,
                                highlight_lines={lineno}))
    if not parts:  # error outside user code (engine/env) — show the tail
        parts.append(Text(err.get("full", "").strip()[-1500:]))
    parts.append(Text(f"\n{err['type']}: {err['message']}",
                      style="bold red"))
    console.print(Panel(Group(*parts), title=f"[bold red]{err['type']}",
                        border_style="red", expand=False))


def _print_user_error_plain(err: dict) -> None:
    print(f"--- {err['type']} " + "-" * 50)
    for frame in err.get("frames") or []:
        path, lineno = frame["file"], frame["line"]
        print(f"  {os.path.basename(path)}:{lineno} in {frame['func']}")
        for n in range(max(1, lineno - 2), lineno + 3):
            line = linecache.getline(path, n).rstrip("\n")
            if line:
                marker = "❱" if n == lineno else " "
                print(f"  {marker} {n:4d} {line}")
    if not err.get("frames"):
        print(err.get("full", "").strip()[-1500:])
    print(f"{err['type']}: {err['message']}")
    print("-" * 66)


# --------------------------------------------------------------------------
# CE-style progress bars
# --------------------------------------------------------------------------

def _play_label(index: int, anims) -> str:
    """ManimCE's exact description strings (scene.py
    _get_animation_time_progression): 'Waiting {n}' for a wait, else
    'Animation {n}: {first_animation}' + ', etc.' when several."""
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


LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")


class _AnimationBars:
    """One tqdm bar per play, fed by total frames rendered so far.

    ``mode`` follows ManimCE's --progress_bar flag exactly:
    'display' (CE default) shows each animation's bar and removes it when
    that animation completes, so one bar replaces the next; 'leave' keeps
    every completed bar as a line in the output; 'none' shows nothing.
    """

    def __init__(self, schedule, fps: int, total_frames: int,
                 mode: str = "display") -> None:
        self.mode = mode
        # schedule: list of (index, start, end, label)
        self.fps = fps
        self.bounds = []
        previous = 0
        for index, start, end, label in schedule:
            boundary = min(total_frames, round(end * fps))
            self.bounds.append((previous, max(boundary, previous), label))
            previous = max(boundary, previous)
        if self.bounds and previous < total_frames:  # fold the closing
            first, _, label = self.bounds[-1]         # frame into the last
            self.bounds[-1] = (first, total_frames, label)  # play's bar
        elif previous < total_frames:
            self.bounds.append((previous, total_frames, "Rendering"))
        self.current = None
        self.position = 0
        try:
            from tqdm import tqdm
            self._tqdm = tqdm if mode != "none" else None
        except ImportError:
            self._tqdm = None

    def _open(self, which: int) -> None:
        first, last, label = self.bounds[which]
        if self._tqdm is not None:
            self.current = self._tqdm(total=last - first, desc=label,
                                      unit="it",
                                      leave=self.mode == "leave")
        elif self.mode != "none":
            print(label, flush=True)
            self.current = None
        else:
            self.current = None
        self.position = which

    def update(self, done: int) -> None:
        if not self.bounds:
            return
        if self.current is None and self._tqdm is not None \
                and self.position == 0 and done <= self.bounds[0][1]:
            self._open(0)
        while True:
            first, last, _ = self.bounds[self.position]
            step = min(done, last) - first
            if self.current is not None:
                self.current.n = max(self.current.n, step)
                self.current.refresh()
            if done <= last or self.position + 1 >= len(self.bounds):
                break
            if self.current is not None:
                self.current.n = last - first
                self.current.close()
            self._open(self.position + 1)

    def close(self) -> None:
        if self.bounds:               # advance through any plays whose
            self.update(self.bounds[-1][1])  # ticks were throttled away
        if self.current is not None:
            self.current.n = self.current.total
            self.current.close()


# --------------------------------------------------------------------------
# The render command
# --------------------------------------------------------------------------

def _load_scene(path: str, name: str | None):
    import manimgx
    namespace = {"__name__": "manimgx_shell"}
    code = compile(open(path).read(), path, "exec")
    exec(code, namespace)
    scenes = {key: value for key, value in namespace.items()
              if isinstance(value, type)
              and issubclass(value, manimgx.Scene)
              and value.__module__ == "manimgx_shell"}
    if name:
        if name not in scenes:
            sys.exit(f"no scene named {name!r} in {path} "
                     f"(found: {', '.join(scenes) or 'none'})")
        return scenes[name], name
    if len(scenes) == 1:
        only = next(iter(scenes))
        return scenes[only], only
    sys.exit(f"{path} defines {len(scenes)} scenes "
             f"({', '.join(scenes) or 'none'}) — name one")


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)

    quality = None
    for flag in list(argv):
        if flag in QUALITY:
            quality = QUALITY[flag]
            argv.remove(flag)

    parser = argparse.ArgumentParser(
        prog="manimgx render",
        description="Render a ManimGX scene with ManimCE-style output "
                    "(per-animation progress bars, trimmed errors). "
                    "Quality shortcuts: -ql -qm -qh -qp -qk, vertical "
                    "9:16: -sql -sqm -sqh -sqk.")
    parser.add_argument("file")
    parser.add_argument("scene", nargs="?")
    parser.add_argument("-o", "--output", default=None)
    parser.add_argument("-r", "--resolution", default=None,
                        metavar="WxH")
    parser.add_argument("--fps", type=int, default=None)
    parser.add_argument("--preset", default="ultrafast")
    parser.add_argument("--crf", type=float, default=23.0)
    parser.add_argument("--fast-updates", action="store_true")
    parser.add_argument("-s", "--image", action="store_true",
                        help="Like ManimGL's -s: skip the video and save "
                             "only the scene's last frame as a PNG.")
    parser.add_argument("-v", "--verbosity", default="INFO",
                        type=str.upper, choices=LOG_LEVELS,
                        help="Like ManimCE: at WARNING and above the "
                             "info lines go quiet and only the progress "
                             "bars (and errors) remain.")
    parser.add_argument("--progress_bar", "--progress-bar",
                        default="display", dest="progress_bar",
                        choices=("display", "leave", "none"),
                        help="ManimCE semantics: display (default) "
                             "replaces each finished bar with the next; "
                             "leave keeps them; none hides them.")
    args = parser.parse_args(argv)
    quiet = LOG_LEVELS.index(args.verbosity) >= LOG_LEVELS.index("WARNING")

    resolution = args.resolution or (quality[0] if quality else "1920x1080")
    fps = args.fps or (quality[1] if quality else 60)

    if args.fast_updates:
        os.environ["MANIMGX_EXPERIMENTAL_FAST_UPDATES"] = "1"

    import manimgx
    width, height = (int(value) for value in resolution.split("x"))
    manimgx.config.pixel_width = width
    manimgx.config.pixel_height = height
    manimgx.config.frame_rate = fps

    scene_path = os.path.abspath(args.file)
    try:
        scene_cls, scene_name = _load_scene(scene_path, args.scene)
    except SystemExit:
        raise
    except BaseException as error:
        print_user_error(user_error_from_exception(error, scene_path))
        return 1

    output = args.output or os.path.join(
        os.path.dirname(scene_path) or ".", f"{scene_name}.mp4")

    # Dry pass: exact schedule + frame count, nothing drawn (~0.01 s).
    schedule = []

    def plan(play, anims):
        schedule.append((play.index, play.start, play.end,
                         _play_label(play.index, anims)))

    try:
        total = scene_cls().render(None, plays=plan).frame_count
    except BaseException as error:
        print_user_error(user_error_from_exception(error, scene_path))
        return 1

    if args.image or not schedule:
        # -s asked for a PNG; a play-less (static) scene gets one
        # automatically too — ManimCE does the same instead of writing
        # a zero-frame video.
        import time
        started = time.time()
        output = args.output or os.path.join(
            os.path.dirname(scene_path) or ".", f"{scene_name}.png")
        if not output.endswith(".png"):
            output = os.path.splitext(output)[0] + ".png"
        if not args.image:
            print("💡 Static scene (no animations) — add self.play(...) "
                  "or self.wait(2) for a video; saving the last frame "
                  "as a PNG (like -s).")
        grabbed = []

        def grab(frame):
            # Only the film's final frame is drawn; the rest are counted.
            if frame.index + frame.repeat >= total:
                grabbed.append(frame.pixels())

        try:
            scene_cls().render(None, frames=grab)
        except BaseException as error:
            print_user_error(user_error_from_exception(error, scene_path))
            return 1
        from PIL import Image
        Image.frombytes("RGBA", (width, height), grabbed[-1]).save(output)
        if not quiet:
            print(f"File ready at '{output}'")
            print(f"Saved last frame of {scene_name}: {resolution} PNG "
                  f"in {time.time() - started:.1f}s")
        return 0

    bars = _AnimationBars(schedule, fps, total, mode=args.progress_bar)
    seen = [0]

    def sink(frame):
        seen[0] = frame.index + frame.repeat
        bars.update(seen[0])

    import time
    started = time.time()
    try:
        scene_cls().render(video=output, preset=args.preset, crf=args.crf,
                           frames=sink)
    except BaseException as error:
        bars.close()
        print_user_error(user_error_from_exception(error, scene_path))
        return 1
    bars.close()
    seconds = time.time() - started
    size = os.path.getsize(output) / 1048576
    if not quiet:   # CE logs these at INFO — silent at -v WARNING+
        print(f"File ready at '{output}'")
        print(f"Rendered {scene_name}: {total} frames, {resolution} "
              f"{fps}fps, {size:.1f} MB in {seconds:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
