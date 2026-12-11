"""gxturbo.particles — ParticleWorld, the mother of five (Ward E).

Smoke/fire/dust/rain/snow all ride ONE machine: a ring buffer of particles
stepped with real forces (vectorized numpy — no python loop), drawn as ONE
MeshMobject of camera-facing quads (sprint-2b law: thousands of things,
a handful of python objects).

Forces (the real equations, no fakes):
  buoyancy   F = buoy * temp * z_hat          (hot gas rises)
  cooling    temp *= exp(-cool*dt)            (rise fades with age)
  drag       F = -drag * vel                  (Stokes: air is syrup)
  curl noise v += swirl * curl(psi)(x,t)      (divergence-free swirls --
                                               Bridson 2007: no clumping)
  extra fields: any callable(pos, vel, t) -> accel, with a wake/sleep switch
  (gxturbo.physics Wind/Vortex/... plug straight in).

Lifecycle: born at a nozzle disk, age, grow (entrainment: r = size0*(1+grow*age)),
fade (same mass, more volume), die at life's end — slot recycled, memory flat.

Render notes:
  - billboards need the camera axes: fx._cam_state (the validated projection).
  - per-frame updates: mob.points = verts  AND  mob.paint = mob.paint.but(fill=rgba)
    (vertex RGBA lives in paint.fill; init_colors does exactly this).
  - dead slots collapse to zero-size + alpha 0: topology never changes.
  - unlit by default (no Material): soft self-colored smoke.
"""
from __future__ import annotations

import time

import numpy as np

from .partition import hex_to_rgba

__all__ = ["ParticleWorld", "CurlNoise"]

_QX = np.array([-1.0, 1.0, 1.0, -1.0])
_QY = np.array([-1.0, -1.0, 1.0, 1.0])
_TRI = np.array([[0, 1, 2], [0, 2, 3]])


class CurlNoise:
    """Divergence-free velocity field: v = curl(psi), psi = sums of traveling
    sine waves (analytic derivatives -> exact curl, fully vectorized)."""

    def __init__(self, rng, nterms=6, scale=0.9, speed=0.6):
        k = rng.normal(size=(3, nterms, 3))
        k = k / np.linalg.norm(k, axis=2, keepdims=True)
        k = k * (scale * rng.uniform(0.6, 1.6, (3, nterms, 1)))
        self.k = k                                     # wavevectors of psi_c
        self.A = rng.uniform(0.5, 1.0, (3, nterms)) / nterms
        self.ph = rng.uniform(0, 2 * np.pi, (3, nterms))
        self.om = rng.uniform(0.5, 1.5, (3, nterms)) * speed

    def grad(self, c, x, t):
        """d(psi_c)/dx_j at points x -> (n,3)."""
        arg = x @ self.k[c].T + self.om[c] * t + self.ph[c]        # (n,m)
        return (np.cos(arg) * self.A[c]) @ self.k[c]               # (n,3)

    def __call__(self, x, t):
        g0, g1, g2 = (self.grad(c, x, t) for c in range(3))
        return np.column_stack([
            g2[:, 1] - g1[:, 2],      # dψz/dy − dψy/dz
            g0[:, 2] - g2[:, 0],      # dψx/dz − dψz/dx
            g1[:, 0] - g0[:, 1],      # dψy/dx − dψx/dy
        ])


class ParticleWorld:
    def __init__(self, scene, n_max=3000, emit_rate=500.0,
                 nozzle=(0.0, 0.0, 0.6), nozzle_r=0.12, nozzle_b=None,
                 life=(2.4, 3.8), v0=0.55, v0_dir=(0.0, 0.0, 1.0), jitter=0.12,
                 temp0=1.0, cool=0.35, buoy=2.2, drag=1.6,
                 swirl=0.9, swirl_scale=0.9, swirl_speed=0.6,
                 grow=0.45, size0=0.06, color="#b8c0c8", alpha0=0.55,
                 floor=None, slump=0.8,
                 seed=7):
        """nozzle_b: দিলে জন্ম হয় nozzle→nozzle_b রেখা বরাবর (দাবানল-সারি,
        বৃষ্টির আকাশ-চাদর)। floor: z-মেঝে — ঠেকলে পড়া থামে, slump-বলে পাশে
        গড়ায় (ঠান্ডা ভারী গ্যাসের gravity-current-এর সৎ-ঘোষিত প্রক্সি:
        ড্রাই-আইস, ধুলা-থিতোনো, তুষার-জমা)। v0_dir: জন্ম-বেগের দিক।"""
        self.scene = scene
        self.n = n_max
        self.rng = np.random.default_rng(seed)
        self.p = dict(emit=emit_rate, nozzle=np.array(nozzle, float),
                      nozzle_r=nozzle_r,
                      nozzle_b=None if nozzle_b is None else np.array(nozzle_b, float),
                      life=life, v0=v0,
                      v0_dir=np.array(v0_dir, float) / max(np.linalg.norm(v0_dir), 1e-9),
                      jitter=jitter,
                      temp0=temp0, cool=cool, buoy=buoy, drag=drag,
                      swirl=swirl, grow=grow, size0=size0, alpha0=alpha0,
                      floor=floor, slump=slump)
        self.curl = CurlNoise(self.rng, scale=swirl_scale, speed=swirl_speed)
        self.fields: dict[str, list] = {}       # name -> [fn, awake]

        self.pos = np.tile(self.p["nozzle"], (n_max, 1))
        self.vel = np.zeros((n_max, 3))
        self.age = np.zeros(n_max)
        self.life = np.ones(n_max)
        self.temp = np.zeros(n_max)
        self.alive = np.zeros(n_max, bool)
        self._acc = 0.0
        self.t = 0.0
        self.ms = 0.0                           # EMA step cost

        rgb = hex_to_rgba(color)[:3]
        self._rgba = np.zeros((n_max * 4, 4))
        self._rgba[:, :3] = rgb
        import manimgx as m
        tris = (_TRI[None] + (np.arange(n_max) * 4)[:, None, None]).reshape(-1, 3)
        self.mobject = m.MeshMobject(self.pos.repeat(4, 0), tris,
                                     vertex_colors=self._rgba.copy())

    # ── extra force fields with a sleep/wake switch (budget rule) ──────────
    def add_field(self, name, fn, awake=False):
        self.fields[name] = [fn, bool(awake)]
        return self

    def wake(self, name):
        self.fields[name][1] = True
        return self

    def sleep(self, name):
        self.fields[name][1] = False
        return self

    # ── one physics tick (vectorized over all alive particles) ─────────────
    def step(self, dt):
        if dt <= 0:
            return
        t0 = time.perf_counter()
        P = self.p
        self.t += dt

        # births: rate accumulator -> fill dead slots
        self._acc += P["emit"] * dt
        k = int(self._acc)
        if k:
            self._acc -= k
            dead = np.nonzero(~self.alive)[0][:k]
            kd = len(dead)
            if kd:
                ang = self.rng.uniform(0, 2 * np.pi, kd)
                rad = P["nozzle_r"] * np.sqrt(self.rng.uniform(0, 1, kd))
                base = P["nozzle"]
                if P["nozzle_b"] is not None:        # রেখা-উৎস: সারি বরাবর জন্ম
                    u = self.rng.uniform(0, 1, (kd, 1))
                    base = P["nozzle"] + u * (P["nozzle_b"] - P["nozzle"])
                self.pos[dead] = base + np.column_stack(
                    [rad * np.cos(ang), rad * np.sin(ang), np.zeros(kd)])
                self.vel[dead] = (P["v0"] * self.rng.uniform(0.8, 1.2, (kd, 1))
                                  * P["v0_dir"]
                                  + self.rng.normal(0, P["jitter"], (kd, 3)))
                self.age[dead] = 0.0
                self.life[dead] = self.rng.uniform(*P["life"], kd)
                self.temp[dead] = P["temp0"] * self.rng.uniform(0.9, 1.1, kd)
                self.alive[dead] = True

        a = self.alive
        if a.any():
            x, v = self.pos[a], self.vel[a]
            self.temp[a] *= np.exp(-P["cool"] * dt)
            acc = np.zeros_like(x)
            acc[:, 2] += P["buoy"] * self.temp[a]            # buoyancy
            acc -= P["drag"] * v                             # Stokes drag
            acc += P["swirl"] * self.curl(x, self.t)         # curl noise
            for fn, awake in self.fields.values():           # gusts etc.
                if awake:
                    acc += fn(x, v, self.t)
            v = v + acc * dt
            x = x + v * dt
            if P["floor"] is not None:               # মেঝে: থামো + পাশে গড়াও
                zf = P["floor"] + 0.02
                on = x[:, 2] < zf
                if on.any():
                    x[on, 2] = zf
                    sink = np.abs(np.minimum(v[on, 2], 0.0))   # পড়ার বেগ →
                    v[on, 2] = 0.0                             # পার্শ্ব-গড়ানো
                    out = x[on, :2] - P["nozzle"][None, :2]
                    out /= np.linalg.norm(out, axis=1, keepdims=True) + 1e-6
                    v[on, :2] += P["slump"] * (sink + 0.3 * dt)[:, None] * out
            self.vel[a] = v
            self.pos[a] = x
            self.age[a] += dt
            self.alive[a] &= (self.age[a] < self.life[a])

        self.ms = 0.9 * self.ms + 0.1 * (time.perf_counter() - t0) * 1e3

    # ── rebuild the single billboard mesh for this frame ───────────────────
    def draw(self, right, up):
        s = np.where(self.alive,
                     self.p["size0"] * (1 + self.p["grow"] * self.age), 0.0)
        fade = np.clip(1 - self.age / self.life, 0.0, 1.0)
        alpha = np.where(self.alive, self.p["alpha0"] * fade
                         / (1 + self.p["grow"] * self.age), 0.0)
        off = (_QX[None, :, None] * right + _QY[None, :, None] * up)  # (1,4,3)
        verts = self.pos[:, None, :] + s[:, None, None] * off
        self.mobject.points = verts.reshape(-1, 3)
        self._rgba[:, 3] = np.repeat(alpha, 4)
        self.mobject.paint = self.mobject.paint.but(fill=self._rgba.copy())   # paint freezes its input — never hand it the live buffer

    @property
    def stats(self):
        return {"alive": int(self.alive.sum()), "cap": self.n,
                "ms": self.ms}
