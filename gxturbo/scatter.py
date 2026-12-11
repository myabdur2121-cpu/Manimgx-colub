"""gxturbo.scatter — stamp an imported model N times into ONE bound mesh.

    from gxturbo.scatter import ModelCrowd
    crowd = ModelCrowd("tree.glb", positions, scales=s, yaws=a)
    self.add(crowd.mobject)                       # one mobject, any N
    crowd.vel[:, 0] = 2.0; self.add(crowd.start())  # optional per-instance motion

Template handling: all parts of the model are merged (same frame math as
io.load_model: y-up -> z-up, ground-snap, xy-center, height normalized to 1),
colors come from textures' average / baseColorFactor / vertex colors — a bound
crowd shares ONE Material, so per-instance color tinting is allowed but real
per-part textures are NOT (use classic mobjects for textured heroes).
"""
import numpy as np
import trimesh
import manimgx as m

from .io import _as_parts


def _template(path, up="y"):
    verts, tris, cols, off = [], [], [], 0
    for p in _as_parts(trimesh.load(path)):
        if not isinstance(p, trimesh.Trimesh):
            continue
        p.merge_vertices(merge_tex=True, merge_norm=True)  # glTF splits verts per
        v = p.vertices                                     # flat normal: 3x bloat
        if up == "y":
            v = v[:, [0, 2, 1]] * [1, -1, 1]
        vis = p.visual
        base = getattr(getattr(vis, "material", None), "baseColorFactor", None)
        if base is not None:
            rgba = np.asarray(base, dtype=float)
            if rgba.max() > 1.0:
                rgba = rgba / 255.0
            c = np.tile(rgba, (len(v), 1))
        else:
            try:
                c = np.asarray(vis.to_color().vertex_colors, float)[:, :4] / 255.0
            except Exception:
                c = np.ones((len(v), 4))
        verts.append(v); tris.append(p.faces + off); cols.append(c); off += len(v)
    v = np.vstack(verts); t = np.vstack(tris); c = np.vstack(cols)
    v[:, :2] -= (v[:, :2].max(0) + v[:, :2].min(0)) / 2      # xy-center
    v[:, 2] -= v[:, 2].min()                                  # ground at z=0
    v /= max(v[:, 2].max(), 1e-12)                            # height = 1
    return v, t, c


class ModelCrowd:
    def __init__(self, path, positions, scales=None, yaws=None, tints=None, up="y"):
        tv, tt, tc = _template(path, up=up)
        n = len(positions)
        positions = np.asarray(positions, float)
        scales = np.full(n, 1.0) if scales is None else np.asarray(scales, float)
        yaws = np.zeros(n) if yaws is None else np.asarray(yaws, float)
        S, T, C = [], [], []
        for i in range(n):
            ca, sa = np.cos(yaws[i]), np.sin(yaws[i])
            R = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1.0]])
            S.append(tv @ R.T * scales[i])
            T.append(tt + i * len(tv))
            C.append(tc * tints[i] if tints is not None else tc)
        self.n, self._tpl_len = n, len(tv)
        self._stamp = np.stack(S)                       # (N,k,3) at origin
        self.pos = positions.copy()
        self.vel = np.zeros((n, 3))
        self.mobject = m.MeshMobject(self._verts(), np.vstack(T), vertex_colors=np.vstack(C))
        self.mobject.set_material(m.Material())

    def _verts(self):
        return (self._stamp + self.pos[:, None]).reshape(-1, 3)

    def start(self, wrap=None):
        def tick(mb, dt):
            self.pos += self.vel * dt
            if wrap is not None:
                self.pos[:, :2] = (self.pos[:, :2] + wrap) % (2 * wrap) - wrap
            mb.points = self._verts()
        self.mobject.add_updater(tick)
        return self
