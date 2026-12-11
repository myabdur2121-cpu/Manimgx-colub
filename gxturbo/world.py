"""gxturbo.world — the Director (Ward H) + Frustum Culling (Ward A).

    world = World(scene)                      # Director: systems registry
    world.register_cullables(mobs)            # static scenery joins the ledger
    world.add_system("frustum", world.frustum_system, awake=False)
    world.attach(host_mob)                    # per-frame tick rides an updater
    ...
    world.wake("frustum")                     # mid-shot ON — one-take demos
    world.stats                               # {"total":N,"drawn":M,"ms":...}

Design (user's rule): pay NOTHING for what the camera cannot see, and every
system has a sleep/wake switch so only the physics a shot needs is awake.
"""
from __future__ import annotations

import time

import numpy as np

import manimgx as m

from .fx import _cam_state


class _System:
    __slots__ = ("name", "update", "awake", "ms")

    def __init__(self, name, update, awake=True):
        self.name, self.update, self.awake, self.ms = name, update, bool(awake), 0.0


class World:
    """Director: owns systems (each with a sleep/wake switch and a cost meter)
    and the cullable-scenery ledger used by the frustum system."""

    def __init__(self, scene):
        self.scene = scene
        self.systems: dict[str, _System] = {}
        # cullable ledger (static scenery): parallel arrays for vector math
        self._mobs: list = []
        self._centers = np.zeros((0, 3))
        self._radii = np.zeros((0,))
        self._visible = np.zeros((0,), bool)   # current on-stage mask
        self._frame_ms = 0.0                   # EMA wall ms per frame
        self._last_wall = None

    # ── Director core ────────────────────────────────────────────────────
    def add_system(self, name, update, awake=True):
        self.systems[name] = _System(name, update, awake)
        return self

    def wake(self, name):
        self.systems[name].awake = True
        return self

    def sleep(self, name):
        sys_ = self.systems[name]
        sys_.awake = False
        if name == "frustum":
            self._restage_all()
        return self

    def attach(self, host):
        """Ride a per-frame updater on `host` (any mobject already on stage)."""
        host.add_updater(lambda mo, dt=0.0: (self._tick(dt), mo)[1])
        return self

    def _tick(self, dt):
        now = time.time()
        if self._last_wall is not None:
            self._frame_ms = 0.9 * self._frame_ms + 0.1 * (now - self._last_wall) * 1e3
        self._last_wall = now
        for sys_ in self.systems.values():
            if not sys_.awake:
                continue
            t0 = time.time()
            sys_.update(self)
            sys_.ms = 0.8 * sys_.ms + 0.2 * (time.time() - t0) * 1e3

    @property
    def stats(self):
        return {
            "total": len(self._mobs),
            "drawn": int(self._visible.sum()) if len(self._mobs) else 0,
            "ms": self._frame_ms,
            "systems": {k: (s.awake, round(s.ms, 2)) for k, s in self.systems.items()},
        }

    # ── cullable ledger ──────────────────────────────────────────────────
    def register_cullables(self, mobs):
        """Static scenery: precompute bounding spheres ONCE (cheap per frame)."""
        cs, rs = [], []
        for mob in mobs:
            fam = [np.asarray(sm.points, float) for sm in mob.get_family()
                   if len(getattr(sm, "points", ())) > 0]
            if fam:
                pts = np.vstack(fam)
                c = (pts.min(0) + pts.max(0)) / 2
                r = float(np.linalg.norm(pts - c, axis=1).max())
            else:                       # GX-T12: grouped mobjects, empty .points
                c = np.asarray(mob.get_center(), float)
                r = 1.0
            cs.append(c); rs.append(r)
        self._mobs.extend(mobs)
        self._centers = np.vstack([self._centers, np.array(cs)]) if cs else self._centers
        self._radii = np.concatenate([self._radii, np.array(rs)]) if rs else self._radii
        self._visible = np.ones(len(self._mobs), bool)
        return self

    def _restage_all(self):
        for i, mob in enumerate(self._mobs):
            if not self._visible[i]:
                self.scene.add(mob)
        self._visible[:] = True

    # ── Frustum Culling (Ward A) ─────────────────────────────────────────
    # Visibility rule = the engine's own projection (fx._screen_uv, validated
    # pixel-perfect): on screen iff t>0, |w.right|*fd*zoom <= W/2*t, same for
    # up with H/2. A sphere of radius r passes if its center test passes with
    # slack r*(norm of the mixed term) — kept conservative (margin=1.15).
    def _vis_mask(self, margin):
        P, view, right, up, fd, zoom, C, _, _ = _cam_state(self.scene.camera)
        W, H = m.config.frame_width, m.config.frame_height
        w = self._centers - P
        t = w @ view
        r = self._radii * margin
        kx = 0.5 * W / (fd * zoom)
        ky = 0.5 * H / (fd * zoom)
        vis = (t > -r)
        vis &= np.abs(w @ right) <= kx * np.maximum(t, 0.0) + r * np.sqrt(1 + kx * kx)
        vis &= np.abs(w @ up) <= ky * np.maximum(t, 0.0) + r * np.sqrt(1 + ky * ky)
        return vis

    def frustum_system(self, world, margin_in=1.1, margin_out=1.45):
        """Hysteresis: enter at the tight margin, leave only past the loose
        one — cuts add/remove churn while the camera pans. Batch add/remove:
        one display-list rebuild instead of thousands."""
        if not self._mobs:
            return
        vis = np.where(self._visible, self._vis_mask(margin_out),
                       self._vis_mask(margin_in))
        changed = vis != self._visible
        if changed.any():
            on = [self._mobs[i] for i in np.nonzero(changed & vis)[0]]
            off = [self._mobs[i] for i in np.nonzero(changed & ~vis)[0]]
            if on:
                self.scene.add(*on)
            if off:
                self.scene.remove(*off)
            self._visible = vis
