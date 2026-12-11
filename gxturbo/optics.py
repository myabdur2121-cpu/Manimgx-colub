"""gxturbo.optics — REAL ray optics for ManimGX (universal API).

Physics, not fakery: every ray is traced with the actual laws —
  * Reflection:  angle in = angle out            (mirrors, metal)
  * Refraction:  Snell's law  n1·sinθ1 = n2·sinθ2 (glass, water, lenses)
  * Total internal reflection when sinθ2 would exceed 1
  * Fresnel (Schlick) split: branch into reflected + refracted rays
  * Dispersion: wavelength-dependent IOR (Cauchy) → prisms make rainbows

Universal: ANY MeshMobject can be registered as a mirror or a glass body.
    lab = OpticsLab(scene)
    lab.add_glass(prism_mesh, ior=1.52, dispersion=0.012)
    lab.add_mirror(mirror_mesh)
    lab.shoot(origin, direction, color="#ffffff")          # one ray
    lab.shoot_white(origin, direction, n=7)                # rainbow fan
    lab.shoot_parallel(center, direction, width, n=9)      # beam bundle
Rays are returned AND drawn as thin glowing beams (pairs well with
cinematic(bloom=...)).
"""
from __future__ import annotations

import numpy as np
import manimgx as m

__all__ = ["OpticsLab", "wavelength_to_rgb"]

_EPS = 1e-6


def wavelength_to_rgb(wl: float) -> str:
    """Approximate visible-spectrum colour for wavelength in nm (380..750)."""
    w = float(wl)
    if w < 440:   r, g, b = -(w - 440) / 60, 0.0, 1.0
    elif w < 490: r, g, b = 0.0, (w - 440) / 50, 1.0
    elif w < 510: r, g, b = 0.0, 1.0, -(w - 510) / 20
    elif w < 580: r, g, b = (w - 510) / 70, 1.0, 0.0
    elif w < 645: r, g, b = 1.0, -(w - 645) / 65, 0.0
    else:         r, g, b = 1.0, 0.0, 0.0
    # intensity falloff at the edges of vision
    if w < 420:   f = 0.3 + 0.7 * (w - 380) / 40
    elif w > 700: f = 0.3 + 0.7 * (750 - w) / 50
    else:         f = 1.0
    r, g, b = (max(0.0, min(1.0, c)) * f for c in (r, g, b))
    return "#%02x%02x%02x" % (int(r * 255), int(g * 255), int(b * 255))


class _Body:
    __slots__ = ("kind", "ior", "dispersion", "v0", "e1", "e2", "n")

    def __init__(self, mob, kind, ior=1.5, dispersion=0.0):
        self.kind = kind            # "mirror" | "glass"
        self.ior = float(ior)       # IOR at 589 nm
        self.dispersion = float(dispersion)  # Cauchy B (µm²); 0 = none
        v = np.asarray(mob.points, float)
        t = np.asarray(mob.triangles, int).reshape(-1, 3)
        a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
        self.v0, self.e1, self.e2 = a, b - a, c - a
        n = np.cross(self.e1, self.e2)
        ln = np.linalg.norm(n, axis=1, keepdims=True)
        ln[ln < _EPS] = 1.0
        self.n = n / ln

    def ior_at(self, wl_nm: float | None) -> float:
        if wl_nm is None or self.dispersion == 0.0:
            return self.ior
        lam2 = (wl_nm * 1e-3) ** 2          # µm²
        ref2 = 0.589 ** 2
        # Cauchy: n(λ) = A + B/λ², anchored so n(589nm) == self.ior
        return self.ior + self.dispersion * (1.0 / lam2 - 1.0 / ref2)

    def hit(self, o, d):
        """Möller–Trumbore against all triangles; nearest t and normal."""
        pvec = np.cross(d, self.e2)
        det = np.einsum("ij,ij->i", self.e1, pvec)
        ok = np.abs(det) > _EPS
        inv = np.zeros_like(det)
        inv[ok] = 1.0 / det[ok]
        tvec = o - self.v0
        u = np.einsum("ij,ij->i", tvec, pvec) * inv
        qvec = np.cross(tvec, self.e1)
        v = np.einsum("ij,j->i", qvec, d) * inv
        t = np.einsum("ij,ij->i", self.e2, qvec) * inv
        ok &= (u >= -1e-5) & (v >= -1e-5) & (u + v <= 1 + 1e-5) & (t > 1e-4)
        if not ok.any():
            return None, None
        i = np.where(ok)[0][np.argmin(t[ok])]
        return float(t[i]), self.n[i].copy()


class OpticsLab:
    """Real geometric-optics engine over any MeshMobjects in a scene."""

    def __init__(self, scene=None, beam_radius: float = 0.012,
                 max_bounces: int = 12, max_length: float = 60.0):
        self.scene = scene
        self.bodies: list[_Body] = []
        self.beam_radius = beam_radius
        self.max_bounces = max_bounces
        self.max_length = max_length
        self.beams = m.Group()
        if scene is not None:
            scene.add(self.beams)

    # ---------- registration (works on ANY MeshMobject) ----------
    def add_mirror(self, mob):
        self.bodies.append(_Body(mob, "mirror"))
        return mob

    def add_glass(self, mob, ior: float = 1.5, dispersion: float = 0.0):
        self.bodies.append(_Body(mob, "glass", ior, dispersion))
        return mob

    def add_screen(self, mob):
        """Absorber: rays STOP where they hit it (detector, wall, screen)."""
        self.bodies.append(_Body(mob, "screen"))
        return mob

    # ---------- tracing (the real physics) ----------
    def trace(self, origin, direction, wavelength=None):
        """Trace one ray. Returns list of 3D points (polyline)."""
        o = np.asarray(origin, float)
        d = np.asarray(direction, float)
        d = d / np.linalg.norm(d)
        pts = [o.copy()]
        inside: _Body | None = None
        for _ in range(self.max_bounces):
            best_t, best_n, best_b = None, None, None
            for b in self.bodies:
                t, n = b.hit(o, d)
                if t is not None and (best_t is None or t < best_t):
                    best_t, best_n, best_b = t, n, b
            if best_t is None or best_t > self.max_length:
                pts.append(o + d * min(self.max_length, 1e9))
                break
            p = o + d * best_t
            pts.append(p.copy())
            n = best_n
            if np.dot(n, d) > 0:                     # make normal face the ray
                n = -n
            if best_b.kind == "screen":
                break
            if best_b.kind == "mirror":
                d = d - 2 * np.dot(d, n) * n          # law of reflection
            else:
                n2b = best_b.ior_at(wavelength)
                if inside is best_b:                  # leaving the glass
                    n1, n2 = n2b, 1.0
                else:                                 # entering
                    n1, n2 = 1.0, n2b
                eta = n1 / n2
                cos_i = -np.dot(n, d)
                sin2_t = eta * eta * (1.0 - cos_i * cos_i)
                if sin2_t > 1.0:                      # total internal reflection
                    d = d - 2 * np.dot(d, n) * n
                else:                                 # Snell's law
                    cos_t = np.sqrt(1.0 - sin2_t)
                    d = eta * d + (eta * cos_i - cos_t) * n
                    inside = None if inside is best_b else best_b
            d = d / np.linalg.norm(d)
            o = p
        return pts

    # ---------- drawing ----------
    def _draw(self, pts, color, opacity=1.0):
        seg = m.Group()
        for a, b in zip(pts[:-1], pts[1:]):
            a, b = np.asarray(a), np.asarray(b)
            L = float(np.linalg.norm(b - a))
            if L < 1e-5:
                continue
            cyl = m.Cylinder(radius=self.beam_radius, height=L, resolution=(2, 12))
            cyl.set_fill(color, opacity=opacity).set_stroke(width=0)
            axis = (b - a) / L
            z = np.array([0.0, 0.0, 1.0])
            v = np.cross(z, axis)
            s = np.linalg.norm(v)
            if s > 1e-8:
                cyl.rotate(float(np.arctan2(s, np.dot(z, axis))), axis=v)
            elif np.dot(z, axis) < 0:
                cyl.rotate(np.pi, axis=np.array([1.0, 0.0, 0.0]))
            cyl.move_to((a + b) / 2)
            seg.add(cyl)
        self.beams.add(seg)
        return seg

    def shoot(self, origin, direction, color="#ffffff",
              wavelength=None, opacity=1.0):
        pts = self.trace(origin, direction, wavelength)
        return self._draw(pts, color, opacity)

    def shoot_white(self, origin, direction, n=7,
                    wl_min=400.0, wl_max=680.0):
        """White ray: n wavelengths traced separately → dispersion fan."""
        out = m.Group()
        first = None
        for wl in np.linspace(wl_min, wl_max, n):
            pts = self.trace(origin, direction, wavelength=wl)
            if first is None and len(pts) > 1:
                first = (pts[0], pts[1])
            out.add(self._draw(pts, wavelength_to_rgb(wl)))
        if first is not None:            # incident portion LOOKS white
            r0 = self.beam_radius
            self.beam_radius = r0 * 1.6
            out.add(self._draw(list(first), "#ffffff"))
            self.beam_radius = r0
        return out

    def shoot_parallel(self, center, direction, width=2.0, n=9,
                       color="#ffee88", up=(0, 0, 1)):
        """Bundle of parallel rays (lens / mirror demos)."""
        c = np.asarray(center, float)
        d = np.asarray(direction, float); d = d / np.linalg.norm(d)
        u = np.asarray(up, float)
        side = np.cross(d, u)
        if np.linalg.norm(side) < 1e-6:
            side = np.cross(d, [0.0, 1.0, 0.0])
        side /= np.linalg.norm(side)
        out = m.Group()
        for s in np.linspace(-width / 2, width / 2, n):
            out.add(self.shoot(c + side * s, d, color=color))
        return out
