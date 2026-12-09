# Changelog

All notable changes to this Colab profile for ManimGX. Dates are commit
dates on `main`; every entry was verified on a real Colab T4 before
merge.

## 2026-10 — "aslike ManimCE" wave

- **Static scenes auto-save a PNG** (`e984beb`) — a scene with no
  `self.play()` renders its last frame as a PNG with a tip, in the
  magic (cold + warm) and the shell, instead of a zero-frame video.
  PNG replays from cache on repeat runs.
- **Flags from manimgl-colab** (`25bc6d6`) — vertical 9:16 presets
  `-sql/-sqm/-sqh/-sqk`, `-qp` 1440p, `-s/--image` last-frame PNG
  (~0.5 s for a 1080p poster), `--display-width/--display-height`
  notebook player sizing.
- **CE output flags** (`a7f9691`) — `-v/--verbosity` and
  `--progress_bar display|leave|none` with ManimCE's exact semantics;
  `display` became the default (each finished bar replaced by the next).
- **Exact ManimCE progress bars in `%%manimgx`** (`517c3f2`) — one tqdm
  bar per play with CE's precise labels from manim v0.18.1 `scene.py`
  (`Animation N: Create(Square)`, `, etc.`, `Waiting N`); the custom
  one-line card is gone from the default path. Fractions serialized for
  the runner protocol; throttled final bars completed on close.
- **Full-tour Colab notebook** (`112bde4`) — `colab/ManimGX_Notebook.ipynb`
  + Open-in-Colab badge in the README.
- **CE-style shell command** (`94f1c51`) — `manimgx render` with CE
  bars and CE rich error panels; unknown subcommands delegate to the
  original CLI; `--classic` keeps the stock renderer.
- **Magic UX wave** (`55d1836`) — live progress in cold and warm
  renders, `!manimgx` launcher installed by `setup()`, CE-style
  summaries.

## 2026-09 — engine ergonomics

- **`%manimgx_warm` resident worker** (`e1df81f`) — 0.03–0.45 s warm
  re-renders vs ~0.9 s cold on a T4; bit-identical output (framemd5);
  NVENC FrameSink probe rejected and documented (upstream #117).
- **`--append` experimental partial-scene cache** (`605713b`) — head
  fast-forward without drawing, lossless stitch; 2.0× on draw-bound
  4K scenes, honest no-gain numbers for updater-heavy ones.
- **`%%manimgx` magic** (`bb846dd`) — quality flags, smart cache,
  inline display, `%manimgx_download`, plugins.

## 2026-09 — foundation

- **Verified `--fast-updates`** (`743531a`) — ~23 % faster on the
  phased-array scene, bit-identical on T4; opt-in.
- **Reproducible phased-array workflow** (`695bb27`, `ea8767b`).
- **Speed-first render profile** (`533a558`).
- **The core trick** (`8aca8af`, `a8ad2d9`) — register Colab's mounted
  NVIDIA Vulkan ICD + EGL vendor files so wgpu picks the T4 instead of
  silently rendering on CPU llvmpipe; GPU guard that refuses to call a
  CPU adapter a GPU run.
