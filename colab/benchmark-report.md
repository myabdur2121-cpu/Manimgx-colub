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

## Sequential pipeline check

`render_batch.py` was exercised on the same T4 with two 1.02-second scenes in one process. The in-process `Scene.render()` calls took 0.744 s and 0.725 s, produced non-empty MP4s, and reported the Tesla T4 adapter. The helper intentionally renders sequentially so scenes reuse the process-wide wgpu device and its pipelines rather than launching competing GPU processes. These brief scenes validate the runner; they do not establish a general speedup factor.
