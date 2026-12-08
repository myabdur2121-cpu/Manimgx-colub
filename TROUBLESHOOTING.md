# Troubleshooting: Colab sees a GPU, but ManimGX renders on CPU

This note records the failure mode encountered while bringing ManimGX up in a Colab GPU runtime, and the tested fix. It is written for the case where `nvidia-smi` sees a T4 but ManimGX renders extremely slowly or does not use the GPU.

## What failed

The Colab VM reported a Tesla T4 through `nvidia-smi`, but the first ManimGX adapter check returned:

```text
backend: Vulkan
device_type: Cpu
driver: llvmpipe
name: llvmpipe (LLVM 21.1.8, 256 bits)
```

The NVIDIA card was present for CUDA compute, but ManimGX's native renderer uses **wgpu with Vulkan**, not CUDA. Colab's container did not register the NVIDIA Vulkan ICD or EGL vendor. With no usable NVIDIA Vulkan adapter, the Linux ManimGX wheel selected its software Vulkan fallback, Mesa `llvmpipe`, and did all drawing on the CPU. In other words, `nvidia-smi` working by itself did not prove that ManimGX had selected the GPU.

## Why the first attempted fix was incomplete

Adding only a Vulkan ICD manifest pointing at `libGLX_nvidia.so.0` still made the Vulkan loader report that it could not create an instance. The NVIDIA driver initialization path also needed its EGL vendor library registered. The tested Colab runtime had the matching libraries mounted under `/usr/lib64-nvidia`, but did not provide either registration manifest by default.

Installing a random or mismatched NVIDIA graphics-driver package was not the right fix: Colab already supplies driver libraries matched to its host driver, and an additional package can conflict with the CUDA stack. The profile registers the libraries already mounted in the runtime instead.

## Tested fix

Before importing ManimGX or initializing its GPU, create both temporary manifests and set the loader variables:

```python
import json, os
from pathlib import Path

nvidia = Path('/usr/lib64-nvidia')
glx = nvidia / 'libGLX_nvidia.so.0'
egl = nvidia / 'libEGL_nvidia.so.0'
assert glx.is_file() and egl.is_file()

icd = Path('/content/manimgx-nvidia-icd.json')
egl_vendor = Path('/content/manimgx-nvidia-egl.json')
icd.write_text(json.dumps({
    'file_format_version': '1.0.0',
    'ICD': {'library_path': str(glx), 'api_version': '1.3.0'},
}))
egl_vendor.write_text(json.dumps({
    'file_format_version': '1.0.0',
    'ICD': {'library_path': str(egl)},
}))

os.environ['VK_DRIVER_FILES'] = str(icd)
os.environ['VK_ICD_FILENAMES'] = str(icd)
os.environ['__EGL_VENDOR_LIBRARY_FILENAMES'] = str(egl_vendor)
os.environ['LD_LIBRARY_PATH'] = f"{nvidia}:{os.environ.get('LD_LIBRARY_PATH', '')}"
```

The notebook applies this setup before its adapter check and render. If ManimGX has already initialized on `llvmpipe` in the current Python process, restarting the Colab runtime is required: the engine keeps its adapter/device for that process, so changing environment variables afterward cannot switch the active device.

## How to verify

Run the GPU diagnostic after setup. The expected adapter is similar to:

```text
backend: Vulkan
device_type: DiscreteGpu
name: Tesla T4
driver: NVIDIA
```

The notebook and batch helper stop when the adapter is still CPU/unknown. Do not treat a successful render or `nvidia-smi` output alone as proof of GPU rendering.

## Measured verification

On the tested standard Colab T4 (driver 580.82.07), with the official `manimgx==0.1.1` wheel, a 3-second 3D surface scene at 1920×1080, 60 fps and x264 `medium` reported 152.3 seconds on the unconfigured `llvmpipe` fallback. After registering the Vulkan and EGL manifests, ManimGX reported `Tesla T4 / Vulkan / DiscreteGpu`: the first GPU render took 12.2 seconds, and subsequent renders took 5.8–6.9 seconds. A separate, matched one-minute T4 test took 128.1 seconds with x264 `medium` and 37.0 seconds with `ultrafast` (CRF 23), but the `ultrafast` MP4 was ~14× larger. The Colab speed profile now defaults to `ultrafast`; use `medium` when file size matters more than speed. The first GPU run includes cold initialization/compilation; these measurements are specific to tested scenes and runtimes, not a universal speed promise. Full details and matched preset results are in [`colab/benchmark-report.md`](colab/benchmark-report.md).

For pipelines with many scenes, [`colab/render_batch.py`](colab/render_batch.py) renders them sequentially in one process so the wgpu device and pipelines can be reused. This avoids parallel processes competing for one Colab GPU; CPU-side scene work, typesetting and video encoding can still limit utilization.
