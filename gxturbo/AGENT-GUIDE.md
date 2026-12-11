# gxturbo AGENT-GUIDE — read this before building big GX scenes

## The one rule
Bind crowds, keep heroes. Things that share a fate (static city, moving traffic)
go into ONE MeshMobject each ("mala"); objects needing individual .animate/Transform
stay classic mobjects. Text/LaTeX/SVG are ALWAYS classic (bezier world, not mesh).

## Why (measured, sandbox CPU 480p24, 48-frame moving scene)
- 2,000 classic Cubes: 94.6 s — profile: 64.4/87.7 s in Python mobject layer,
  ~37 s of it just re-computing bounding boxes. GPU nearly idle.
- Same 2,000 bound: 3.5 s. 10,000 bound: 9.7 s. Build: 6.6 s -> 0.02 s.
- A GX Cube is secretly a VGroup of 6 squares: 2,000 "cubes" = 12,000+ mobjects.

## Trap ladder (GX-T1..T7)
- T1 VMobject-solid: multi-face solids baked into one VMobject render as NOTHING
  (planar fill; closed solid's Newell normals sum to 0). Use MeshMobject.
- T2 vertex_colors must be (n,4) RGBA; (n,3) dies as "struct.error: pack expected 76 items".
- T3 z is UP (Blender-style). y-up worlds come out sideways.
- T4 shared-corner boxes shade like pebbles (averaged normals). Flat shading = per-face
  verts: 24/box, vertex_colors repeated 24x.
- T5 moving-mesh RAM: 20,000 moving boxes OOM a 1.9 GB sandbox (per-frame uploads);
  fine on Colab (12 GB). Cap sandbox tests at ~10k moving.
- T6 independent per-instance motion works vectorized: state tables pos/vel,
  `pos += vel*dt`, one `mo.points = ...` assignment. No Python loops.
- T7 mixing kinds in one mesh is fine (road + building = one mobject, per-vertex
  colors differ); one mesh = one Material though.

## Colab/T4
Rendering side of these scenes on T4: use ../colab (GPU guard first — llvmpipe trap).
T4 benchmark of gxturbo scenes: NOT measured yet (sandbox numbers above are the baseline).
