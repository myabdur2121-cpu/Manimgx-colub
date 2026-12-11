"""gxturbo.io — bring outside 3D models (Blender exports etc.) into ManimGX.

load_model(path) -> list of MeshMobjects, already:
  - converted y-up -> z-up (glTF/OBJ convention vs GX's Blender-style z-up),
  - ground-snapped (lowest point on z=0) and xy-centered,
  - optionally scaled so the largest dimension == `size`,
  - textured (real texture + UVs when the file has them; else vertex/material color).

Formats: anything trimesh reads — .glb/.gltf (Blender: File->Export->glTF), .obj, .stl, .ply.
.blend itself is NOT loadable (Blender's private format): export first.
"""
import numpy as np
import trimesh
import manimgx as m


def _as_parts(scene):
    if isinstance(scene, trimesh.Scene):
        return scene.dump()          # transforms applied, world coords
    return [scene]


def load_model(path, size=None, ground=True, center=True, up="y", exclude=()):
    """exclude: name substrings to skip (e.g. exclude=("skbox",) drops a baked skybox)."""
    parts_in = [p for p in _as_parts(trimesh.load(path)) if isinstance(p, trimesh.Trimesh)]
    if exclude:
        parts_in = [p for p in parts_in
                    if not any(e in str(p.metadata.get("name", "")) for e in exclude)]
    if not parts_in:
        raise ValueError(f"no mesh geometry found in {path}")

    # shared frame math over ALL parts so multi-part models keep their layout
    all_v = np.vstack([p.vertices for p in parts_in])
    if up == "y":                     # y-up file -> z-up GX: (x,y,z) -> (x,-z,y)
        all_v = all_v[:, [0, 2, 1]] * [1, -1, 1]
    scale = 1.0
    if size is not None:
        extent = (all_v.max(0) - all_v.min(0)).max()
        scale = float(size) / max(extent, 1e-12)
    shift = np.zeros(3)
    if center:
        mid = (all_v.max(0) + all_v.min(0)) / 2
        shift[:2] = -mid[:2] * scale
    if ground:
        shift[2] = -all_v[:, 2].min() * scale

    mobs = []
    for p in parts_in:
        v = p.vertices
        if up == "y":
            v = v[:, [0, 2, 1]] * [1, -1, 1]
        v = v * scale + shift
        tris = p.faces
        uvs, tex, vcols = None, None, None
        vis = p.visual
        if getattr(vis, "kind", None) == "texture" and vis.uv is not None:
            img = getattr(getattr(vis, "material", None), "baseColorTexture", None)
            if img is not None:
                tex = np.asarray(img.convert("RGBA"), dtype=np.uint8)
                uvs = np.asarray(vis.uv, dtype=float)
                uvs = np.column_stack([uvs[:, 0], 1.0 - uvs[:, 1]])   # glTF v -> image row
        if tex is None:
            base = getattr(getattr(vis, "material", None), "baseColorFactor", None)
            if base is not None:
                rgba = np.asarray(base, dtype=float)
                if rgba.max() > 1.0:          # bytes -> 0..1
                    rgba = rgba / 255.0
                vcols = np.tile(rgba, (len(v), 1))
            else:
                try:
                    vc = vis.to_color().vertex_colors
                    vcols = np.asarray(vc, dtype=float)[:, :4] / 255.0
                except Exception:
                    vcols = None
        mob = m.MeshMobject(v, tris, vertex_colors=vcols, uvs=uvs, texture=tex)
        mob.set_material(m.Material())
        mob.model_name = str(p.metadata.get("name", ""))
        mobs.append(mob)
    return mobs


def describe(path):
    """Direction-sense helper: sizes, part names, where the base is."""
    parts = _as_parts(trimesh.load(path))
    out = []
    for p in parts:
        if isinstance(p, trimesh.Trimesh):
            ext = p.vertices.max(0) - p.vertices.min(0)
            out.append({"name": getattr(p, "metadata", {}).get("name", "?"),
                        "verts": len(p.vertices), "tris": len(p.faces),
                        "extent_xyz": np.round(ext, 3).tolist(),
                        "visual": getattr(p.visual, "kind", None)})
    return out
