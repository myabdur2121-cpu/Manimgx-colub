"""gxturbo.partition — block-instancing with a MEASURED cost model (Ward A).

User's law (2026-10-05): the block count is NEVER a guess.  Two costs pull in
opposite directions:

    python side:  every mobject costs alpha ms/frame        -> rises with B
    gpu side:     half-seen boundary blocks waste triangles -> falls as 1/sqrt(B)

    cost(B) = c0 + alpha*B + beta*T/sqrt(B)        (T = total triangles)

Calculus gives the closed-form bottom of the U:

    B* = (beta*T / (2*alpha)) ** (2/3)

alpha/beta are fitted from bench points on the SAME hardware (fit_cost_model),
so the same two constants predict B* for ANY instanced set — a city, a forest,
a particle field — only N and T change.  Scene-agnostic by construction.

Workflow:
    bank = MeshBank()
    bank.add(verts, tris, rgba)          # one instance, world-space verts
    blocks = bank.build_blocks(B)        # B spatial tiles -> B MeshMobjects
    # bench several B values, then:
    c0, a, b = fit_cost_model(samples, n_tris=bank.n_tris)
    B_star   = optimal_blocks(a, b, n_tris=bank.n_tris)
"""
from __future__ import annotations

import numpy as np

__all__ = ["MeshBank", "grid_labels", "fit_cost_model", "optimal_blocks",
           "flat_cone", "hex_to_rgba"]


# ── small geometry helpers ──────────────────────────────────────────────────
def hex_to_rgba(h, a=1.0):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)] + [a])


def flat_cone(radius, height, segments=12):
    """Flat-shaded cone, base on z=0, apex at z=height.
    Per-face vertices (GX-T14: shared corners average normals -> pebbles)."""
    ang = np.linspace(0, 2 * np.pi, segments + 1)
    ring = np.c_[np.cos(ang), np.sin(ang), np.zeros(segments + 1)] * radius
    apex, cen = np.array([0, 0, height], float), np.zeros(3)
    verts, tris = [], []
    for i in range(segments):
        a, b = ring[i], ring[i + 1]
        q = len(verts); verts += [a, b, apex]; tris.append([q, q + 1, q + 2])
        q = len(verts); verts += [b, a, cen];  tris.append([q, q + 1, q + 2])
    return np.array(verts), np.array(tris, int)


# ── spatial partition ───────────────────────────────────────────────────────
def grid_labels(centers, n_blocks):
    """Tile the xy bounding box into ~n_blocks cells (aspect-aware grid).
    Returns compact int labels (0..B-1), one per instance."""
    c = np.asarray(centers, float)
    lo, hi = c[:, :2].min(0), c[:, :2].max(0)
    span = np.maximum(hi - lo, 1e-9)
    aspect = span[0] / span[1]
    gx = max(1, int(round(np.sqrt(n_blocks * aspect))))
    gy = max(1, int(round(n_blocks / gx)))
    ix = np.clip(((c[:, 0] - lo[0]) / span[0] * gx).astype(int), 0, gx - 1)
    iy = np.clip(((c[:, 1] - lo[1]) / span[1] * gy).astype(int), 0, gy - 1)
    raw = ix * gy + iy
    _, labels = np.unique(raw, return_inverse=True)   # drop empty cells
    return labels


class MeshBank:
    """Collect many small instances, then bind them into few MeshMobjects.

    Same pixels, ~99% fewer python objects: the engine's per-mobject work
    (the measured 873 ms/frame at 8078 objects) collapses to per-BLOCK work.
    """

    def __init__(self):
        self._v, self._t, self._c = [], [], []     # per instance
        self.n_tris = 0

    def add(self, verts, tris, rgba):
        """One instance: world-space verts (n,3), tris (m,3), one rgba color."""
        self._v.append(np.asarray(verts, float))
        self._t.append(np.asarray(tris, int))
        self._c.append(np.asarray(rgba, float))
        self.n_tris += len(tris)
        return self

    def __len__(self):
        return len(self._v)

    def build_blocks(self, n_blocks, material=None):
        """-> list of MeshMobject, one per (non-empty) spatial tile."""
        import manimgx as m                         # lazy: keep module testable off-GPU
        centers = np.array([v.mean(0) for v in self._v])
        labels = (np.zeros(len(self._v), int) if n_blocks <= 1
                  else grid_labels(centers, n_blocks))
        blocks = []
        for b in range(labels.max() + 1):
            idx = np.nonzero(labels == b)[0]
            verts, tris, cols, off = [], [], [], 0
            for i in idx:
                verts.append(self._v[i])
                tris.append(self._t[i] + off)
                cols.append(np.repeat(self._c[i][None], len(self._v[i]), 0))
                off += len(self._v[i])
            mob = m.MeshMobject(np.vstack(verts), np.vstack(tris),
                                vertex_colors=np.vstack(cols))
            mob.set_material(material or m.Material(roughness=0.9))
            blocks.append(mob)
        return blocks


# ── measured cost model ─────────────────────────────────────────────────────
def fit_cost_model(samples, n_tris):
    """samples = [(B, ms_per_frame)] measured on one scene with n_tris total.
    Least-squares fit of  ms(B) = c0 + alpha*B + beta*n_tris/sqrt(B).
    Returns (c0, alpha, beta)."""
    B = np.array([s[0] for s in samples], float)
    y = np.array([s[1] for s in samples], float)
    A = np.c_[np.ones_like(B), B, n_tris / np.sqrt(B)]
    (c0, a, b), *_ = np.linalg.lstsq(A, y, rcond=None)
    return float(c0), float(a), float(b)


def optimal_blocks(alpha, beta, n_tris, lo=1, hi=None):
    """Bottom of the U:  B* = (beta*n_tris / (2*alpha)) ** (2/3), clamped.
    beta<=0 means the gpu side is flat at this triangle budget -> B*=lo.
    alpha<=0 means python cost is unmeasurably small -> B*=hi."""
    if alpha <= 0:
        return int(hi or 1)
    if beta <= 0:
        return int(lo)
    b = (beta * n_tris / (2 * alpha)) ** (2 / 3)
    b = max(float(lo), min(b, float(hi) if hi else b))
    return max(1, int(round(b)))
