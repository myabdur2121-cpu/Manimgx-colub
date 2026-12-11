"""gxturbo.energy — real energy bookkeeping for any PhysicsWorld.

Law of conservation, measured live:
    KE = ½ m v²        (every hero + every crowd instance)
    PE = m g h         (height above the world's floor)

    meter = EnergyMeter(world)            # any PhysicsWorld
    meter.kinetic(); meter.potential(); meter.total()
    bars = meter.bars(scene, at=(8,0,0))  # live KE/PE/E bar chart (3D, unlit)
"""
from __future__ import annotations

import numpy as np
import manimgx as m

__all__ = ["EnergyMeter"]


class EnergyMeter:
    def __init__(self, world, g: float = 9.8):
        self.world, self.g = world, g

    # ---------- the real numbers ----------
    def kinetic(self) -> float:
        ke = 0.0
        for h in self.world.heroes:
            ke += 0.5 * h["mass"] * float(np.dot(h["vel"], h["vel"]))
        for c in self.world.crowds:
            cr = c["crowd"]
            v = getattr(cr, "vel", None)
            if v is not None:
                ke += 0.5 * c["mass"] * float((np.asarray(v) ** 2).sum())
        return ke

    def potential(self) -> float:
        fl = float(self.world.floor or 0.0)
        pe = 0.0
        for h in self.world.heroes:
            z = float(h["mob"].get_center()[2]) - h["lift"] - fl
            pe += h["mass"] * self.g * max(0.0, z)
        for c in self.world.crowds:
            cr = c["crowd"]
            p = getattr(cr, "pos", None)
            if p is not None:
                z = np.maximum(0.0, np.asarray(p)[:, 2] - fl)
                pe += c["mass"] * self.g * float(z.sum())
        return pe

    def total(self) -> float:
        return self.kinetic() + self.potential()

    # ---------- live 3D bar chart ----------
    def bars(self, scene, at=(8.0, 0.0, 0.0), width=0.55, gap=0.35,
             scale=None, colors=("#ff5e4d", "#4da6ff", "#ffd24d")):
        """Three live bars: KE (red), PE (blue), Total (gold). Unlit so they
        read like a HUD. `scale` = world-units per energy-unit (auto if None)."""
        at = np.asarray(at, float)
        e0 = max(self.total(), 1e-6)
        sc = scale if scale is not None else 3.0 / e0
        group = m.Group()
        bars = []
        for i, c in enumerate(colors):
            b = m.Cube(side_length=1.0).set_fill(c, opacity=1)
            bars.append(b)
            group.add(b)
        scene.add(group)
        meter = self

        def upd(_g, dt=0.0):
            vals = [meter.kinetic(), meter.potential()]
            vals.append(vals[0] + vals[1])
            for i, (b, v) in enumerate(zip(bars, vals)):
                hgt = max(0.02, v * sc)
                b.become(m.Cube(side_length=1.0).set_fill(colors[i], opacity=1))
                b.stretch(width, 0); b.stretch(width, 1); b.stretch(hgt, 2)
                b.move_to(at + np.array([0.0, i * (width + gap), hgt / 2]))
            return _g

        upd(group)
        group.add_updater(upd)
        return group
