# Manimgx-colub

A Google Colab GPU profile and sequential render helper for [ManimGX](https://github.com/academa-labs/manimgx).

This project does **not** fork or patch ManimGX's rendering engine. It installs the official native wheel and configures Colab's mounted NVIDIA graphics libraries so wgpu can use the T4/Vulkan adapter instead of silently falling back to CPU `llvmpipe`.

## Quick start

1. Open [`colab/ManimGX_Colab.ipynb`](colab/ManimGX_Colab.ipynb) in Google Colab.
2. Select **Runtime → Change runtime type → T4 GPU** (or another supported NVIDIA GPU).
3. Run the notebook cells in order. The GPU guard must report `Vulkan`, `DiscreteGpu`, and the NVIDIA adapter before you render.
4. Edit the example scene or use your own. The Colab speed profile uses 1920×1080 at 60 fps and x264 `ultrafast` (CRF 23). This renders quicker but creates larger files; use `--preset medium` when smaller files matter more than speed.

The current profile expects the NVIDIA GLX/EGL libraries already exposed by a Colab GPU runtime. It creates temporary Vulkan/EGL manifests in `/content`; it does not replace the host driver. On a CPU runtime or if those libraries are missing, the guard stops rather than reporting a CPU render as a GPU run.

## Included phased-array scene

The repository includes [`videos/phased_array_two_min.py`](videos/phased_array_two_min.py), a mixed 2D/3D, two-minute phased-array visualization. Follow the [reproduction guide](colab/README.md#reproduce-the-phased-array-video) to render it with explicit `ql`, `qm`, or `qh` profiles and save a timing report. Its experimental updater optimization is available through the wrapper's opt-in `--experimental-fast-updates` flag; without the flag, the original render path remains the default. The MP4 outputs are intentionally git-ignored; the source is the reproducible artifact.

If Colab shows a GPU in `nvidia-smi` but ManimGX still runs slowly, see [Troubleshooting: GPU visible, CPU rendering](TROUBLESHOOTING.md). The root cause we encountered was a missing Vulkan ICD **and** EGL vendor registration, which left ManimGX on CPU `llvmpipe` despite the T4 being present.

## Multi-scene pipeline

For repeated scenes, upload `colab/render_batch.py` and the scene files to `/content`, then run them sequentially in one process:

```sh
python /content/render_batch.py \
  /content/scene_a.py:SceneA /content/scene_b.py:SceneB \
  --resolution 1920x1080 --fps 60 --preset ultrafast
```

This reuses the process-wide wgpu device and pipeline caches, avoiding one GPU initialization per scene and avoiding multiple processes contending for one GPU. It writes MP4s and `render-batch.json`. Unlike the official `manimgx render` CLI, it does not generate storyboards or layout reports; use that CLI when those QA artifacts are needed.

## Flags and knobs

Every speed knob is opt-in or documented with measured numbers; defaults favor correctness over speed.

| Knob | Where | Default | Effect |
|---|---|---|---|
| `--profile ql/qm/qh` | `render_profile.py` | `qm` | maps Manim-style quality names to explicit resolution/fps (GX has no `-ql` aliases) |
| `--preset` / `PRESET` | wrapper, batch, notebook | `ultrafast` | x264 speed-vs-size: `ultrafast` ≈3.5–4× faster, ~14× larger files than `medium` ([report](colab/benchmark-report.md)) |
| `--crf` | `render_profile.py` | 25 | x264 quality; lower = better/larger |
| `--experimental-fast-updates` (env `MANIMGX_EXPERIMENTAL_FAST_UPDATES=1`) | wrapper / scene | **off** | memoizes unchanged updater inputs in the phased-array scene: **~23 % faster, verified bit-identical on T4** (framemd5, 1801 frames — see report); stays opt-in because the guarantee is only as good as the memo keys |
| `VK_DRIVER_FILES`, `VK_ICD_FILENAMES`, `__EGL_VENDOR_LIBRARY_FILENAMES`, `LD_LIBRARY_PATH` | GPU profile | set by notebook | register Colab's mounted NVIDIA libs so wgpu picks the T4 instead of silent `llvmpipe` — the core trick of this repo |

## Diagnostics and benchmark

- [`colab/diagnostics.py`](colab/diagnostics.py): verifies the actual adapter and performs warm/cold-aware CLI timing.
- [`colab/benchmark-report.md`](colab/benchmark-report.md): measurements from a real Colab T4 runtime, plus limitations and exact settings.
- [`colab/README.md`](colab/README.md): detailed setup and fair-comparison guidance.

Colab GPU availability and contention vary. The included results are a smoke test, not a timing guarantee for every scene or GPU model.

## Attribution and scope

ManimGX is maintained by Academa Labs; this repository only supplies a Colab deployment profile and helpers. ManimGX's own source, trademarks, bundled components, and licenses remain with their respective owners. See the upstream [ManimGX repository](https://github.com/academa-labs/manimgx) and its license notices.
