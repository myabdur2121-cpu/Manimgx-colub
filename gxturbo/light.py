"""gxturbo.light — lighting recipes that work in GX (learned by rendering).

GX's real arsenal (all engine-native): AmbientLight, SunLight(shadows),
PointLight(color,intensity,radius), SpotLight(toward,angle,softness,shadows),
EnvironmentLight(hdr_path|None=built-in studio) + Material(metallic,roughness,
reflectance). Metals MIRROR the environment; one EnvironmentLight per scene.

This module adds the recipes the engine does NOT ship:
  beam()        visible light shaft (god-ray) — translucent UNLIT cone
  make_glass()  shiny-translucent glass look (no true refraction in GX)
  make_metal()  mirror/brushed presets
"""
import numpy as np
import manimgx as m


def beam(apex, target, r_end, color="#bfe3ff", opacity=0.12, segs=24):
    """A searchlight's visible shaft. Pair with a SpotLight at the same points.
    MUST stay unlit (no .set_material) — a Material would shade the fake cone."""
    apex, target = np.asarray(apex, float), np.asarray(target, float)
    ax = target - apex
    ax = ax / np.linalg.norm(ax)
    tmp = np.array([0, 0, 1.0]) if abs(ax[2]) < 0.9 else np.array([1.0, 0, 0])
    u = np.cross(ax, tmp); u /= np.linalg.norm(u); v = np.cross(ax, u)
    th = np.linspace(0, 2 * np.pi, segs, endpoint=False)
    ring = target[None] + r_end * (np.cos(th)[:, None] * u + np.sin(th)[:, None] * v)
    cone = m.MeshMobject(np.vstack([apex[None], ring]),
                         np.array([[0, 1 + i, 1 + (i + 1) % segs] for i in range(segs)]))
    return cone.set_fill(color, opacity=opacity)


def make_glass(mob, tint="#cfe9ff", opacity=0.25):
    """Shiny translucent glass LOOK (GX has no refraction/transmission —
    light does not bend; good for panes, bubbles, domes, bottles)."""
    mob.set_fill(tint, opacity=opacity)
    if hasattr(mob, "set_stroke"):
        mob.set_stroke(width=0)
    return mob.set_material(m.Material(metallic=0.0, roughness=0.05, reflectance=1.0))


def make_metal(mob, roughness=0.08, color=None):
    """Mirror (roughness<=0.08) to brushed (0.3). Needs an EnvironmentLight to
    have something to reflect — EnvironmentLight() alone gives a studio."""
    if color is not None:
        mob.set_fill(color, opacity=1)
    if hasattr(mob, "set_stroke"):
        mob.set_stroke(width=0)
    return mob.set_material(m.Material(metallic=1.0, roughness=roughness))
