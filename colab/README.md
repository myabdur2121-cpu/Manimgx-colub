# ManimGX on Google Colab (native GPU profile)

This folder adds a Colab deployment profile to the upstream ManimGX project. It does **not** fork or replace the Rust renderer: Colab installs the official native `manimgx` wheel, so scenes use the same wgpu renderer and x264 encoder as a normal Linux installation. The root [troubleshooting note](../TROUBLESHOOTING.md) explains the CPU fallback issue encountered and why the NVIDIA Vulkan and EGL manifests must both be registered. For speed-first Colab exports, the notebook and batch helper use x264 `ultrafast` at CRF 23; this keeps the CRF quality target but can make files substantially larger than `medium`.

## Why this avoids avoidable slowdowns

- Use a Colab **GPU runtime** and verify ManimGX's actual wgpu adapter before rendering. Colab exposes CUDA but may omit Vulkan/EGL registration manifests; the setup writes temporary manifests pointing to the NVIDIA libraries already mounted by Colab. This enables ManimGX's Vulkan path without replacing the driver or renderer. The notebook stops if the engine is still on a CPU adapter (including bundled lavapipe), rather than silently presenting a CPU render as a GPU run.
- Reuse Colab's Python when it is already 3.13+. For older runtimes, install an isolated Python 3.13 and a prebuilt wheel. This avoids compiling the Rust engine in each temporary Colab session. The project requires Python 3.13+.
- Keep rendering in ManimGX's native process. It already requests the high-performance adapter and overlaps GPU startup with CLI/scene loading. This profile does not add Python multiprocessing or copy frames through Python, both of which can create new bottlenecks.
- Benchmark warm runs separately from the first run and preserve full-resolution / full-fps defaults unless you explicitly ask for a draft.

## Start

1. Open `ManimGX_Colab.ipynb` in Colab.
2. In **Runtime → Change runtime type**, choose **T4 GPU** (or another available GPU).
3. Run the setup cell. It creates `/content/manimgx-venv` and installs `manimgx==0.1.1` there.
4. Run the GPU diagnostic cell. It must report a Vulkan backend and `DiscreteGpu` (the adapter name should be the allocated NVIDIA GPU). If it reports CPU/lavapipe, stop there: the notebook will not render and hide the issue.
5. Edit the example scene cell, render, and display the MP4.

The runtime needs outbound access to PyPI the first time it installs the wheel. `/content` is ephemeral; copy completed videos to Drive or download them before the runtime is reset. No Drive mount, account token, or Colab CLI is required for the notebook workflow.

## Reproduce the phased-array video

The scene source is `videos/phased_array_two_min.py` and defines `PhasedArray`. After cloning this repository into the Colab VM and running the notebook's setup and GPU-diagnostic cells, use `colab/render_profile.py` to render it with a named output profile. The wrapper validates the Vulkan GPU, streams progress heartbeats, measures both renderer and command wall time, and writes a JSON report beside the MP4.

```sh
# In Colab, after the setup and GPU check in ManimGX_Colab.ipynb:
!git clone https://github.com/myabdur2121-cpu/Manimgx-colub.git /content/Manimgx-colub
%cd /content/Manimgx-colub

!python colab/render_profile.py videos/phased_array_two_min.py \\
  --scene PhasedArray --profile ql \\
  --output /content/PhasedArray_ql.mp4

!python colab/render_profile.py videos/phased_array_two_min.py \\
  --scene PhasedArray --profile qm \\
  --output /content/PhasedArray_qm.mp4

from google.colab import files
files.download('/content/PhasedArray_qm.mp4')
files.download('/content/PhasedArray_qm.mp4.json')
```

Profiles are explicit equivalents, not built-in ManimGX `-q*` flags: `ql` = 854×480 at 15 fps, `qm` = 1280×720 at 30 fps, and `qh` = 1920×1080 at 60 fps. The wrapper defaults to x264 `ultrafast` and CRF 25; override with `--preset` or `--crf` when file size or compression quality matters more. The adjacent `.mp4.json` report records the adapter, settings, render time, output size, and SHA-256. Colab credentials are never stored in this repository; each operator must have their own access to a GPU runtime.

### Experimental updater optimization

For the phased-array scene only, the wrapper accepts `--experimental-fast-updates`. It skips repeated work for unchanged beam geometry and stops updating objects after they are fully hidden. The flag is **off by default**, so ordinary renders retain the original path. On one Colab T4 at `ql` settings (854×480, 15 fps, ultrafast, CRF 25), three runs averaged 106.0 s on the original path and 85.7 s with the experiment; all tested MP4s had the same SHA-256. These results are specific to this scene/runtime, not a guarantee. The flag name is provisional and may change later.

```sh
python colab/render_profile.py videos/phased_array_two_min.py \\
  --scene PhasedArray --profile ql \\
  --output /content/PhasedArray_ql_experimental.mp4 \\
  --experimental-fast-updates
```

## Fair performance checks

`diagnostics.py bench SCENE.py` does a priming render, then reports per-run wall time and the renderer's own render-time report. Each CLI run is a fresh process, so its timing includes process startup and GPU initialization; the priming run may warm OS/driver caches but does not leave the GPU context resident. Compare the **same scene, resolution, fps, quality/preset, and allocated GPU model**, with the same priming policy. Keep first-run/setup time separate, and do not compare a warm render with another renderer's cold start.

For multi-scene pipelines, `render_batch.py SCENE_A.py:ClassA SCENE_B.py:ClassB` renders scenes **sequentially in one Python process**. The native engine keeps a process-wide wgpu device and pipeline cache, so this avoids recreating the GPU context for every scene and avoids competing parallel jobs. Example:

```sh
python /content/render_batch.py \\
  /content/scene_a.py:SceneA /content/scene_b.py:SceneB \\
  --resolution 1920x1080 --fps 60 --preset ultrafast
```

It writes MP4s and `render-batch.json`; unlike `manimgx render`, it does not create storyboards or run layout checks. Use the official CLI for those review/QA outputs.

GPU utilization is not expected to remain at 100% for every scene. Scene evaluation, typesetting, data transfer and H.264 encoding can be CPU-bound; short or simple scenes may finish before the GPU is fully occupied. A notebook cannot guarantee a fixed render time on Colab's shared hardware. This profile prevents accidental software rendering and avoids adding render-pipeline stages. On the tested Colab T4, the unmodified `manimgx==0.1.1` wheel selected `Tesla T4 / Vulkan / DiscreteGpu` once the missing Colab ICD/EGL manifests were registered. For the same 3-second 3D surface scene at 1920×1080, 60 fps and `medium` preset, the first GPU CLI render reported 12.2 s; subsequent GPU runs reported 6.9, 5.8 and 6.9 s (median 6.9 s). With the unconfigured Colab runtime, the same wheel selected CPU `llvmpipe` and the render reported 152.3 s. A one-minute, 1080p60 rotating-surface run took 128.1 s at `medium` (9.5 MB) and 37.0 s at `ultrafast` (133.5 MB), with the same scene/CRF/adapter across separate T4 sessions. This is about 3.5× faster at the cost of a much larger file; see the [benchmark report](benchmark-report.md). These are environment-specific measurements, not a universal speed guarantee; broader comparisons need matched hardware and settings.

## Files

- `ManimGX_Colab.ipynb` — setup, hardware guard, editable example, render, preview and repeatable benchmark.
- `diagnostics.py` — adapter inspection and repeatable CLI render timing from a shell.
- `render_profile.py` — one-scene `ql`/`qm`/`qh` profile render with GPU guard, progress heartbeat, and JSON timing/hash report.
- `render_batch.py` — sequential multi-scene MP4 export in one process, reusing the GPU/device and pipelines.
- `benchmark-report.md` — the tested T4 adapter and render-time measurements, with caveats.
