# Colab GPU integration report

**Run date:** 2026-12-08  
**Runtime:** Google Colab T4, standard shape  
**Driver:** NVIDIA 580.82.07  
**Runtime Python:** 3.13.16  
**ManimGX:** official `manimgx==0.1.1` PyPI wheel (unmodified renderer)

## Main finding

The stock Colab container reported a T4 in `nvidia-smi`, but ManimGX selected `llvmpipe` (`device_type=Cpu`) because the NVIDIA Vulkan ICD and EGL vendor manifests were absent. Registering Colab's already-mounted, version-matched libraries at `/usr/lib64-nvidia/libGLX_nvidia.so.0` and `libEGL_nvidia.so.0` changed the engine's actual adapter to:

```text
backend: Vulkan
device_type: DiscreteGpu
name: Tesla T4
driver: NVIDIA 580.82.07
```

No alternate driver package was installed and no renderer source was changed.

## Same-scene render timing

A 3-second animated 3D sine/cosine surface (`resolution=(64, 64)`) was rendered at 1920×1080, 60 fps, x264 `medium` preset. Each row is ManimGX's own `rendered in ...` time; the same Python package, source, output settings and T4 VM were used.

| Path | Adapter | First render | Subsequent renders | Subsequent median |
|---|---|---:|---:|---:|
| Colab before ICD/EGL registration | CPU `llvmpipe` | 152.3 s | — | — |
| Colab profile | NVIDIA T4 / Vulkan | 12.2 s | 6.9 s, 5.8 s, 6.9 s | 6.9 s |

All outputs were non-empty and had the same size (369,989 bytes). The first GPU render includes cold initialization/compilation; the later runs are reported separately. The first CPU render is shown as a fallback diagnostic, not as a controlled warmed-cache benchmark. These numbers are an integration test, not a universal performance promise or a broad comparison against other GPUs.

A separate simple 2D smoke render (2.5 seconds of animation, 1920×1080 at 60 fps) selected the same T4 adapter and took 2.5, 3.0 and 2.8 seconds in three CLI runs (median 2.8 s renderer time; 3.78 s median end-to-end process wall time).

## Speed-preset comparison

To isolate the large encoder difference, the exact upstream `benchmarks/scenes/orbit_manimgx.py` scene (10-second surface + curve + moving ball + orbiting camera) was run three times per preset on a Colab T4 with the same ManimGX wheel, 1920×1080, 60 fps and CRF 23:

| x264 preset | Renderer times | Median | Median command wall | Output size |
|---|---:|---:|---:|---:|
| `ultrafast` | 13.2, 8.4, 8.2 s | 8.4 s | 9.02 s | 43.7 MB |
| `medium` | 33.3, 34.3, 32.9 s | 33.3 s | 34.15 s | 5.65 MB |

The first `ultrafast` run is cold; later runs are faster. `ultrafast` was about 4.0× faster than `medium` for this T4 scene, but produced a much larger file. The upstream README benchmark used `ultrafast`; comparing it with our earlier `medium` Colab run was not a fair preset comparison.

## One-minute speed-profile check

The same 60-second 3D rotating-surface scene was rendered at full HD and 60 fps in two separate T4 sessions, using the same official wheel, CRF and Vulkan adapter:

| Preset | Renderer time | End-to-end CLI wall | MP4 size |
|---|---:|---:|---:|
| `medium` | 128.1 s | 129.3 s | 9.52 MB |
| `ultrafast` | 37.0 s | 37.68 s | 133.46 MB |

That is about **3.46× faster** with `ultrafast`, at the cost of roughly 14× the file size. `ffprobe` confirmed the output stream as H.264, 1920×1080, 60/1 fps and 3601 frames (60.0167 s including ManimGX's closing frame). Based on this measurement, the Colab notebook, diagnostics helper and batch helper now default to `ultrafast` at CRF 23; users can switch `PRESET` / `--preset` back to `medium` when compact output matters more than speed. Results are specific to these scenes and shared T4 runtimes; the original engine and rendering code are unchanged.

## Sequential pipeline check

`render_batch.py` was exercised on the same T4 with two 1.02-second scenes in one process. The in-process `Scene.render()` calls took 0.744 s and 0.725 s, produced non-empty MP4s, and reported the Tesla T4 adapter. The helper intentionally renders sequentially so scenes reuse the process-wide wgpu device and its pipelines rather than launching competing GPU processes. These brief scenes validate the runner; they do not establish a general speedup factor.

## Two-minute phased-array draft render

The repository's `videos/phased_array_two_min.py` scene was rendered on a Colab Tesla T4 / Vulkan with x264 `ultrafast`, CRF 25. ManimGX does not implement the familiar `-ql` alias; the documented equivalent is 854×480 at 15 fps. The resulting H.264 file is 120.067 s, 1,801 frames, approximately 12.9 MB.

| Run | ManimGX render time | CLI wall time | Notes |
|---|---:|---:|---|
| QL-equivalent, T4 run 1 | 128.2 s | 129.73 s | Initial measured render |
| QL-equivalent, repeat | 113.0 s | 114.33 s | Same scene/profile; Colab allocation and runtime state can vary |

These are observations for this scene and shared T4 allocations, not a timing guarantee. Use `colab/render_profile.py` to reproduce the profile and write a per-render JSON report.

## Fast-updates flag verification (2026-12-11)

**Runtime:** fresh Colab T4 session, driver 580.82.07, official `manimgx==0.1.1` wheel, this repo's ICD/EGL manifests (`Tesla T4 / Vulkan / DiscreteGpu` confirmed by the wrapper's GPU guard).
**Scene:** `videos/phased_array_two_min.py` (`PhasedArray`, 120 s) via `colab/render_profile.py`, `ql` profile (854×480, 15 fps), x264 `ultrafast`, CRF 25. Two runs per mode, alternating, same session.

| Mode | CLI wall | Renderer time | MP4 size |
|---|---:|---:|---:|
| default (flag off) | 114.3 s, 105.1 s | 111.2 s, 103.1 s | 12.9 MB |
| `--experimental-fast-updates` | 84.1 s, 83.6 s | 82.3 s, 81.8 s | 12.9 MB |

About **23 % faster** (median renderer time 107.2 s → 82.1 s) on this scene and VM.

**Correctness:** `ffmpeg -f framemd5` over all 1801 decoded frames per file —
off-vs-off **IDENTICAL** (the scene renders deterministically on this adapter),
and off-vs-on **IDENTICAL**: the memoization keys capture every input that
affects the updater output, so skipping unchanged recomputation is bit-exact
here. The flag remains opt-in because that guarantee is only as good as the
keys; any future updater input must be added to them. Timings vary with
shared-T4 contention; the identity result does not.

## Cross-engine context (ManimGX vs a tuned ManimGL stack)

Measured on Colab T4 sessions (2026-12-08…10), same scene pairs hand-ported to
both APIs, 60 fps, end-to-end wall time, cold caches. ManimGX: official wheel
+ this repo's GPU profile, x264 `ultrafast`. ManimGL: `manimgl-colab`
(NVENC h264, scene cache disabled for fairness).

| Scene | Res | ManimGX | ManimGL (v2.12, start of exercise) | ManimGL (v2.15 + warm mode) |
|---|---|---:|---:|---:|
| 120-circle 2D LaggedStart | 1080p60 | 5.6 s | 9.8 s | 5.8 s |
| 96×96 animated surface | 1080p60 | 6.1 s | 9.9 s | 5.5–6.1 s |
| 96×96 animated surface | 2160p60 | 23.0 s | 25.8 s | 14.2 s |

Honest notes, both directions: ManimGX won every HD case against the untuned
stack and its lead prompted the ManimGL-side optimizations; after those, HD is
a tie and 4K favors the NVENC pipeline (hardware encoder; ~14× smaller files
than `ultrafast` x264 at matched quality settings). Encoder presets dominate
such comparisons — match them before quoting either engine. Scenes, drivers
and shared-VM contention all shift these numbers; treat them as one measured
data point, not a ranking.

## `--append` partial-cache verification (2026-12-12, one T4 session)

Mechanism: ManimGX's public `FrameSink` draws a frame only when `pixels()`
is called, so the head of an append-only edit can be fast-forwarded without
drawing; only the tail is drawn, encoded (x264, same preset/crf), and
concatenated onto the cached head with `ffmpeg -c copy`.

Correctness (lavapipe, deterministic Demo scene):
- tail raw frames vs full-render frames at the same indices: **sha256
  IDENTICAL** (60/60 frames); full-vs-full also identical (136/136).
- stitched vs one-shot encode: SSIM All 0.9999 (encoder artifacts only).
- guards verified: head edit → refused (prefix guard); scene got shorter →
  refused; chained append (append on append) → works.

Timing (T4, same session, `--no-display`):

| case | full | append | note |
|---|---|---|---|
| phased-array `-ql` (updater-heavy) | 108.6 s | 101.5 s | ~7 % — Python state stepping dominates and still runs |
| 96×96 Surface 4K60 (draw-bound) | 27.2 s | **13.9 s** | **2.0×** — drawing+encoding of the head skipped |
| trivial scene `-ql` | 0.9 s | 1.3 s | subprocess overhead loses; use a full render |

Process isolation: an in-process engine left resident in the kernel slowed
the next CLI render from ~109 s to 362.9 s (same scene, same session); the
shipped implementation therefore renders in a throwaway subprocess, after
which a CLI render measured normal (2.6 s on the pollution probe).

## Warm resident worker + NVENC probe (2026-12-12, one T4 session)

### Where the time goes at 4K

`Film.export` on the 96×96 Surface 4K60 scene (ultrafast, crf 23): wall
21.8–27.9 s, of which **x264 21.0–21.9 s** — the CPU encoder is ~96 % of
the critical path on Colab's 2 vCPUs. Pure draw+readback (FrameSink,
pixels asked, nothing encoded): **12.8 s** (stable across two runs).

### NVENC via FrameSink: measured and REJECTED

h264_nvenc accepts `rgba` input directly, so no CPU colour conversion is
needed — but piping 601 raw 4K frames (~20 GB) through stdin still costs
more than it saves: nvenc p4 34.3 s, p1 33.9 s, sink+libx264 52.2 s, vs
**21.8 s native**. The transport, not the encoder, is the wall; zero-copy
NVENC (GPU memory → encoder) is only possible inside the engine. Noted as
follow-up context for upstream issue academa-labs/manimgx#117.

### Warm resident worker: shipped as `%manimgx_warm`

One persistent process keeps the wgpu device and pipeline caches hot:

| render | cold CLI | warm (2nd+) |
|---|---|---|
| small scene, 854×480@15 (direct API loop) | 0.81–0.83 s | **0.03 s** |
| small scene via `%%manimgx` magic (T4) | 0.79 s | **0.05 s** |
| resolution switch ql→qm→ql in one process | — | 0.08–0.45 s, metadata correct |

First warm render pays ~1.8 s engine init. Warm output vs CLI output:
**framemd5 IDENTICAL** (bit-exact). The worker runs outside the notebook
kernel; with warm on, renders route through it, so the kernel never holds
the GPU and the resident-engine contention documented in the `--append`
section does not apply.
