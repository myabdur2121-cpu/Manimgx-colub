"""gxturbo — big fast 3D worlds for ManimGX.

The idea in one line: a thousand things bound into ONE MeshMobject ("mala"),
all per-frame math done as numpy tables — the Python per-mobject layer
(which profiling showed eats ~73% of a big scene's wall time) is bypassed.

Measured (sandbox CPU, 480p24, 48 frames, independently moving boxes + camera):
  classic 2,000 Cubes : 94.6 s     bound 2,000 : 3.5 s   (27x)
  bound  10,000       : 9.7 s      bound 20,000: OOM in 1.9 GB sandbox (fine on Colab)

Default = fast bound path. Escape hatches for per-object animation: see README.
"""
from .instanced import BoxWorld, flat_box_template

__all__ = ["BoxWorld", "flat_box_template"]

from .physics import Physics, PhysicsWorld, Gravity, Wind, Vortex, Attractor, Turbulence, Flock
from .io import load_model, describe
from .blend import blend2glb
from .scatter import ModelCrowd
from .light import beam, make_glass, make_metal
from .props import glass_vessel
from .fx import sky_dome, pond_banks, glassify, screenify, cinematic, mirrorize, waterize, plane_grid
from .optics import OpticsLab, wavelength_to_rgb
from .energy import EnergyMeter

from .world import World
from .partition import MeshBank, grid_labels, fit_cost_model, optimal_blocks, flat_cone, hex_to_rgba
from .meter import CostMeter
from .particles import ParticleWorld, CurlNoise
