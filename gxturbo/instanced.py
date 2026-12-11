"""Bound ("instanced") worlds: many similar solids as ONE MeshMobject.

GX facts this module encodes (learned the hard way — see AGENT-GUIDE):
- z is UP in GX 3D scenes (Blender-style).
- MeshMobject(vertices, triangles, vertex_colors) — vertex_colors MUST be (n,4) RGBA.
- Flat (sharp-edged) shading needs per-face vertices: 24 per box, not 8
  (shared corners average normals -> boxes render as pebbles).
- Never bake multi-face solids into one VMobject (planar-fill assumption ->
  Newell normals cancel -> renders as nothing).
"""
import numpy as np
import manimgx as m

def flat_box_template():
    """(24,3) vertices + (12,3) triangles of a unit box, base on z=0, flat-shaded."""
    c = np.array([[x, y, z] for z in (0, 1) for y in (0, 1) for x in (0, 1)], float) - [0.5, 0.5, 0.0]
    faces = [[0,1,3,2],[4,6,7,5],[0,4,5,1],[2,3,7,6],[0,2,6,4],[1,5,7,3]]
    bv = np.array([c[i] for f in faces for i in f])
    bt = np.array([[q, q+1, q+2, q, q+2, q+3] for q in range(0, 24, 4)]).reshape(-1, 3)
    return bv, bt

class BoxWorld:
    """N boxes bound into one MeshMobject, with optional per-instance velocities.

    sizes (N,3), positions (N,3: base-center, z=0 plane), colors (N,3|4) 0..1.
    .mobject -> add it to the scene.  .start(wrap=extent) -> independent motion.
    """
    def __init__(self, sizes, positions, colors=None, material=True):
        self.sizes = np.asarray(sizes, float)
        self.pos = np.asarray(positions, float).copy()
        n = len(self.sizes)
        bv, bt = flat_box_template()
        self._base = bv[None] * self.sizes[:, None]                      # (N,24,3)
        tris = (bt[None] + (np.arange(n) * 24)[:, None, None]).reshape(-1, 3)
        vcols = None
        if colors is not None:
            colors = np.asarray(colors, float)
            if colors.shape[1] == 3:
                colors = np.column_stack([colors, np.ones(n)])
            vcols = np.repeat(colors, 24, axis=0)
        self.mobject = m.MeshMobject(self._verts(), tris, vertex_colors=vcols)
        if material:
            self.mobject.set_material(m.Material())   # lit + shadows
        self.vel = np.zeros((n, 3))

    def _verts(self):
        return (self._base + self.pos[:, None]).reshape(-1, 3)

    def start(self, wrap=None):
        """Attach an updater: pos += vel*dt each frame (vectorized); optional wrap-around."""
        def drive(mo, dt):
            self.pos += self.vel * dt
            if wrap is not None:
                e = float(wrap)
                self.pos[:, 0] = (self.pos[:, 0] + e) % (2 * e) - e
                self.pos[:, 1] = (self.pos[:, 1] + e) % (2 * e) - e
            mo.points = self._verts()
        self.mobject.add_updater(drive)
        return self
