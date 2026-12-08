# Phased Array — two-minute mixed 2D/3D animation

`phased_array_two_min.py` is a 120-second visualization of beam steering by phase alone. It combines a live 2D wave field, equations and polar readout with an 8×8 3D antenna array and a 3D beam scan. The scene is adapted from Academa Labs' MIT-licensed ManimGX `examples/phased_array.py`; attribution and SPDX notices are preserved in the source.

## Reproduce

The source defines `PhasedArray`. Follow [`../colab/README.md`](../colab/README.md) to set up a Colab GPU, verify Vulkan, and render it with the documented `ql`, `qm`, or `qh` profile. ManimGX does not accept the built-in `-ql` / `-qm` aliases directly; the wrapper maps them to explicit resolution and frame-rate settings. MP4 files and storyboards are ignored by Git so the source repository stays small.

## Verified T4 renders

These are measurements on Colab Tesla T4 / Vulkan using the official `manimgx==0.1.1` wheel, x264 `ultrafast`, CRF 25. Shared-GPU timings vary; the two QL rows are separate runs, not a guaranteed benchmark interval.

| Profile | Resolution / fps | Duration | ManimGX render time | CLI wall time | Approx. MP4 size |
|---|---:|---:|---:|---:|---:|
| Full-HD export | 1920×1080 / 30 | 120.033 s | 197.18 s | — | 55.77 MB |
| QL-equivalent, run 1 | 854×480 / 15 | 120.067 s | 128.2 s | 129.73 s | 12.9 MB |
| QL-equivalent, repeat | 854×480 / 15 | 120.067 s | 113.0 s | 114.33 s | 12.9 MB |

The MP4 deliverables are kept in the working workspace but are intentionally not committed to the repository; generate them from the source using the commands in the Colab guide.
