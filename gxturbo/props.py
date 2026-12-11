"""gxturbo.props — reusable scene props, starting with glassware.

glass_vessel(): a believable glass container with optional liquid.
Encodes the hard-won recipes:
  - DOUBLE WALL (outer+inner shell): silhouette edges stack more alpha,
    so rims/sides read denser than the middle — the real-glass cue GX's
    no-refraction renderer can't give otherwise.
  - bright LIP ring at the top edge (fresnel-ish sparkle).
  - Z-FIGHT SAFE: every near-coplanar face is offset 2-15 mm (GX-T15).
  - liquid sits INSIDE the inner wall with its own bright surface disc.
"""
import numpy as np
import manimgx as m


def _tube(r, h, segs=64, bottom=True, z0=0.0):
    th = np.linspace(0, 2 * np.pi, segs, endpoint=False)
    ring = np.column_stack([np.cos(th) * r, np.sin(th) * r])
    v0 = np.column_stack([ring, np.full(segs, z0)])
    v1 = np.column_stack([ring, np.full(segs, z0 + h)])
    verts = [v0, v1]; tris = []
    for i in range(segs):
        j = (i + 1) % segs
        tris += [[i, segs + i, segs + j], [i, segs + j, j]]
    if bottom:
        verts.append(np.array([[0, 0, z0]])); c = 2 * segs
        tris += [[c, (i + 1) % segs, i] for i in range(segs)]
    return np.vstack(verts), np.array(tris)


def _disc(r, z, segs=64):
    th = np.linspace(0, 2 * np.pi, segs, endpoint=False)
    verts = np.vstack([[0, 0, z],
                       np.column_stack([np.cos(th) * r, np.sin(th) * r, np.full(segs, z)])])
    tris = np.array([[0, 1 + i, 1 + (i + 1) % segs] for i in range(segs)])
    return verts, tris


def glass_vessel(radius=0.58, height=1.7, at=(0, 0, 0), fill=0.75,
                 liquid_color="#2e8fd0", glass_tint="#d9eeff",
                 glass_opacity=0.14, wall=0.045, segs=72):
    """Returns a list of mobjects: [outer wall, inner wall, lip ring,
    (liquid, liquid surface if fill>0)]. Base sits at `at` (on the table)."""
    at = np.asarray(at, float)
    out = []
    glass_mat = m.Material(metallic=0.0, roughness=0.04, reflectance=1.0)

    gv, gt = _tube(radius, height, segs, bottom=True, z0=0.004)      # off table
    outer = m.MeshMobject(gv + at, gt)
    outer.set_fill(glass_tint, opacity=glass_opacity); outer.set_material(glass_mat)
    iv, it = _tube(radius - wall, height - 0.02, segs, bottom=True, z0=0.018)
    inner = m.MeshMobject(iv + at, it)                                # 14 mm above
    inner.set_fill(glass_tint, opacity=glass_opacity * 0.8); inner.set_material(glass_mat)
    lv, lt = _tube(radius + 0.006, 0.05, segs, bottom=False, z0=height - 0.025)
    lip = m.MeshMobject(lv + at, lt)
    lip.set_fill("#f2fbff", opacity=0.55); lip.set_material(glass_mat)
    out += [outer, inner, lip]

    if fill and fill > 0:
        lw = radius - wall - 0.012                                    # inside inner
        wh = height * fill
        wv, wt = _tube(lw, wh, segs, bottom=True, z0=0.034)           # 16 mm above inner
        liq = m.MeshMobject(wv + at, wt)
        liq.set_fill(liquid_color, opacity=0.5)
        liq.set_material(m.Material(roughness=0.08, reflectance=0.9))
        sv, st = _disc(lw, 0.034 + wh)
        surf = m.MeshMobject(sv + at, st)
        surf.set_fill("#7cc4ef", opacity=0.6)
        surf.set_material(m.Material(roughness=0.05, reflectance=1.0))
        out += [liq, surf]
    return out
