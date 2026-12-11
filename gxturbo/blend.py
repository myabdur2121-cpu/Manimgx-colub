"""gxturbo.blend — the .blend -> .glb bridge.

ManimGX cannot read .blend (Blender's private format). This module shells out to a
headless Blender to export glTF, which gxturbo.io.load_model() then reads.

    from gxturbo.blend import blend2glb
    glb = blend2glb("scene.blend")            # -> scene.glb next to it
    parts = load_model(glb, size=8)

Blender binary discovery order: explicit arg -> $BLENDER_BIN -> `blender` on PATH
-> /home/user/.cache/blender/blender-*/blender (sandbox install; conversion is
CPU-only, no GPU needed). On Colab use blender-colab-kit's installer first.
"""
import glob as _glob
import os
import shutil
import subprocess
from pathlib import Path

_EXPORT = (
    "import bpy,sys; "
    "bpy.ops.export_scene.gltf(filepath=sys.argv[-1], export_format='GLB', "
    "export_apply=True, export_yup=True)"
)


def find_blender(blender_bin=None):
    cands = [blender_bin, os.environ.get("BLENDER_BIN"), shutil.which("blender")]
    cands += sorted(_glob.glob("/home/user/.cache/blender/blender-*/blender"))
    for c in cands:
        if c and Path(c).is_file():
            return c
    raise FileNotFoundError(
        "No Blender binary found. Install one (see gxturbo/blend.py docstring) "
        "or pass blender_bin=/path/to/blender."
    )


def blend2glb(blend_path, glb_path=None, blender_bin=None, timeout=600):
    blend_path = Path(blend_path)
    glb_path = Path(glb_path) if glb_path else blend_path.with_suffix(".glb")
    bl = find_blender(blender_bin)
    r = subprocess.run(
        [bl, "-b", str(blend_path), "--python-expr", _EXPORT, "--", str(glb_path)],
        capture_output=True, text=True, timeout=timeout,
    )
    if not glb_path.is_file():
        raise RuntimeError(f"export failed:\n{r.stdout[-800:]}\n{r.stderr[-400:]}")
    return str(glb_path)
