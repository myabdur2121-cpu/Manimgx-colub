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

## 2D binding (tested 2026-12-11)
Many 2D shapes CAN be bound into one VMobject (multi-subpath): 24 mixed
squares+circles rendered fine, strokes included (unlike meshes). Mechanics:
concatenate each shape's .points; gaps between shapes create the subpath breaks.

Measured (drifting squares, 48 frames, 480p sandbox):
  N=2,000 : classic 7.1 s vs bound 5.3 s  (1.3x)
  N=10,000: classic 29.5 s vs bound 17.2 s (1.7x)
Verdict: 2D gains are MODEST — a 2D Square is one light mobject (unlike Cube=VGroup
of 6), and engine-side bezier tessellation dominates either way. Bind 2D only at
~5k+ shapes; classic 2D is fine below that. (3D is where binding is 20-30x.)

### Trap GX-T8: per-point fill rows map to subpaths in a NON-OBVIOUS ORDER
`blob.paint = blob.paint.but(fill=rows)` (one RGBA row per point) DOES give
per-shape solid colors, but assignment order came out reversed/reordered vs
subpath order (3 pure-color squares rendered B,G,R instead of R,G,B; a 24-square
grid showed cross-block gradients). Engine-side ordering not yet decoded.
WORKAROUND until then: color buckets — one bound VMobject per color family
(e.g. 10 buckets x 1,000 shapes still collapses 10,000 -> 10 mobjects).

## T4 GPU benchmark (2026-12-11, session 'gx', adapter verified "Tesla T4 DiscreteGpu Vulkan")
Same scenes as sandbox table (48 frames, 480p24):

| scene                      | sandbox CPU | Colab T4 | lesson |
|---|---|---|---|
| classic 2,000 moving Cubes | 94.6 s | **124.3 s — SLOWER!** | GPU cannot help a Python-bound scene; Colab's CPU is weaker than the sandbox's. The definitive proof of the diagnosis. |
| bound 2,000                | 4.4 s  | 2.8 s | |
| bound 2,000 independent    | 3.5 s  | 2.8 s | |
| bound 20,000 independent   | 6.8 s (OOM at 20k? no: 6.8 was static; moving 20k OOM'd sandbox) | **6.7 s, no OOM** (12 GB RAM) | |
| bound 2,000 + sun/shadows/AO | 17.3 s | **7.6 s (2.3x)** | shadows/AO are the GPU-heavy part — exactly where T4 pays. |

Rule of thumb: unlit bound scenes are already near engine-floor in the sandbox;
go to T4 when you turn on shadows/AO, scale past sandbox RAM, or render long/1080p.
GPU env recipe for headless CLI = colab/diagnostics.py manifests
(VK_DRIVER_FILES + __EGL_VENDOR_LIBRARY_FILENAMES + LD_LIBRARY_PATH=/usr/lib64-nvidia).

## Model import (gxturbo/io.py, added 2026-12-11)
`load_model(path, size=3)` -> list of lit MeshMobjects. Reads whatever trimesh reads
(.glb/.gltf/.obj/.stl/.ply). Blender users: File->Export->glTF (.blend itself is
unreadable — Blender's private format; headless convert via blender-colab-kit if needed).
Auto direction-sense: y-up -> z-up swap, ground-snap (lowest point to z=0), xy-center,
optional size normalize. Real textures pass through (MeshMobject takes uvs= + texture=
as a (h,w,4) uint8 array; flip V: uv_row = 1 - v). `describe(path)` prints parts/extents
before loading. Proof: Khronos Duck.glb — textured, shadowed, grounded on first try
(4.6 s render, sandbox 480p).

### Multi-part import (proven on Khronos VC.glb — a 167-part virtual city)
`load_model()` keeps the model's own layout (shared frame math across parts) and
tags each mobject with `.model_name`. New arg `exclude=("skbox",)` skips parts by
name substring — ESSENTIAL for models that ship a baked skybox (a giant textured
box that swallows the camera; the first render was "inside the sunset wall").
Workflow: `describe(path)` first -> spot junk parts (skybox, huge extents) ->
load with exclude. 159 textured parts + sun shadows: 48 frames in 11 s (sandbox).
Parts render as separate mobjects (textures differ per part -> can't be one
Material); binding imported parts into crowds = next ladder step.

## .blend -> GX bridge (gxturbo/blend.py, added 2026-12-11)
`blend2glb("scene.blend")` shells a headless Blender to export GLB (1.5 s for a
small scene), then `load_model()` eats it. Blender discovery: arg -> $BLENDER_BIN
-> PATH -> /home/user/.cache/blender/blender-*/blender. Conversion is CPU-only —
no GPU/Colab needed. Sandbox install recipe:
  curl -sL -o b.tar.xz https://download.blender.org/release/Blender5.2/blender-5.2.5-linux-x64.tar.xz
  tar xJf b.tar.xz -C ~/.cache/blender/   # + apt install libxkbcommon0 libsm6
Verified end-to-end: .blend (Suzanne + house, Principled BSDF colors) -> glb -> GX
render with correct colors, ground-snap, shadows.

### Trap GX-T9: material colors arrive as baseColorFactor, NOT textures/vertex colors
A Blender material with a plain Base Color exports as glTF baseColorFactor (a
4-number factor on the material, no image). First render came out ALL WHITE.
io.py now reads it: texture image -> uvs+texture; else baseColorFactor -> tiled
vertex_colors; else trimesh to_color() fallback. If an import looks white, check
which of the three the file actually uses (describe() + vis.material).

## Import x binding: ModelCrowd (gxturbo/scatter.py, added 2026-12-11)
`ModelCrowd(glb_path, positions, scales=, yaws=, tints=)` stamps an imported model
N times into ONE MeshMobject (template: parts merged, z-up, ground-snapped,
height-normalized to 1 so `scales` IS world height). Optional `.vel` + `.start(wrap=)`
like BoxWorld. Colors: baseColorFactor/vertex colors survive; real textures do NOT
(one mesh = one Material) — textured heroes stay classic. Proof: tree.blend ->
blend2glb -> 2,000-tree forest (176k verts), scale/yaw/tint jitter, sun shadows,
48 frames in 25 s sandbox, family=1. Full pipeline uses every gxturbo door:
blend.py -> io.py -> scatter.py -> one lit scene.

## Complexity: proven, with two new traps (2026-12-11)
Shape complexity passes through the pipe untouched: DamagedHelmet.glb (15,452 tris,
photo texture) rendered in 7.8 s; a procedural Blender oak (1,018 objects, 152,236
tris, recursive branching) rendered in 24.5 s — same load_model call as a cube.
What does NOT pass (yet): PBR extras — normal/roughness/metallic maps. Only
baseColor (texture or factor) is wired. Shape = full fidelity; material = basic.

### Trap GX-T10: glTF triples vertices (flat-shading splits) -> crowd OOM
glTF export splits shared vertices per flat normal: the oak's 26k-tri LOD carried
78,628 verts (3x). ModelCrowd x50 = 3.9M verts = 873 MB mobject = OOM in the 2 GB
sandbox. FIX (now in scatter.py): p.merge_vertices(merge_tex=True, merge_norm=True)
on template parts -> 78k -> ~15k verts, same silhouette (GX re-smooths normals).

### LOD workflow for complex-model crowds (the game-studio move)
Hero tree = full 152k tris, classic/standalone. Crowd = Blender Decimate
(ratio 0.15-0.2, headless script) -> 26k tris -> ModelCrowd. 50 complex oaks:
763k verts, build 0.7 s, 48 lit frames in 178 s sandbox (shadow-heavy lavapipe;
T4 cuts shadows ~2.3x). Sandbox RAM budget: keep bound crowds under ~1M verts.

## Physics pillar v1 (gxturbo/physics.py, added 2026-12-11)
Physics on bound crowds is just per-frame (N,3) table math — no per-object Python.
`Physics(world, gravity=9.8, bounce=0.55, friction=0.1, drag=0, walls=9.5).attach()`
works on anything with .pos/.vel/._verts()/.mobject (BoxWorld AND ModelCrowd —
scatter.py now shares the same pos/vel structure). Features: gravity, floor
restitution + settle (kills micro-jitter below |vz|<0.15), ground friction, air
drag, wall reflection. Proof: 1,500-cube rain + 500-cube fountain, both with sun
shadows, 3.5 s clip in 24 s sandbox.
HONEST LIMIT (v1): no cube-vs-cube collision — bodies pass through each other
(fine for rain/confetti/fountains/debris; piles/stacks need a broadphase grid =
v2, build it when a real video demands it, per the living-tool rule).

## Physics v2 — the real toolbox (2026-12-11)
physics.py grew from 5 rules to a layered library (all still (N,3) table math):
  FORCES (composable list): Gravity(g,dir) | Wind(v,gust,freq) | Vortex(swirl,
    pull,lift,core,gain,ceiling) | Attractor(point,mu) point-gravity | Turbulence
  CONTACT: floor+walls (v1) PLUS object-object collisions — radius= turns on
    sphere contacts via scipy cKDTree broadphase + impulse response (restitution=).
    900 poured cubes now form a REAL PILE instead of passing through each other.
  SPIN: spin=True gives every instance an angular velocity; stamps tumble via
    vectorized Rodrigues rotation (debris looks alive).
  BRAINS: Flock(radius,separation,alignment,cohesion,home,homing,vmin,vmax) —
    boids as a force; birds cluster into a wandering murmuration.
Measured (480p24 sandbox, lit+shadows): pile 900 w/ collisions 4s clip -> ~28 s;
tornado 2,200 w/ spin 4s -> 20.6 s; flock 600 5s -> 16.4 s.

### Trap GX-T11: force-push vortices fling bodies outward
Adding tangential ACCELERATION builds speed until centrifugal runaway empties the
scene. Model a tornado as a WIND FIELD instead: steer velocity toward a target
spiral flow, acc=(v_target-vel)*gain. (Same lesson for any swirling field.)

### Trap GX-T12: multiple heavy scenes in ONE python process OOM the sandbox
lavapipe+mobject memory accumulates across Scene().render() calls; the 3rd scene
died at 2 GB. Render one scene per process (separate python invocations).

v3 backlog (living-tool: build when a video needs it): box-accurate contacts /
stacking, ropes & cloth (spring networks), SPH fluid puddles, breakable joints.

## PhysicsWorld — the UNIVERSAL physics API (2026-12-11; user-driven redesign)
User requirement: physics must apply to EVERY object, not just bound crowds.
`PhysicsWorld` is now the front door (class Physics stays as the crowd-only
fast path internally):

    world = PhysicsWorld(forces=[Gravity()], floor=0, walls=9)
    world.add(any_mobject, velocity=, radius=, mass=, spin=, bounce=)
    world.add_crowd(boxworld_or_modelcrowd)
    world.attach()            # ONE updater simulates everything

- add() takes ANY mobject: classic Cube/Sphere, imported duck, whatever —
  radius/mass auto-estimated from its bounding box (override when needed);
  motion via .shift(), spin via .rotate() (classic path is fine for heroes).
- Heroes and crowds share forces, floor/walls, and ONE collision broadphase
  with per-body radius + mass-weighted impulses: the duck shoves cubes aside
  (visible clearing ring), heavy pushes light.
- Proof: duck + spinning Cube + Sphere + 800-cube rain, all interacting,
  4.5 s clip in 32 s sandbox.
- Contact model is SPHERES (per body). Good for debris/characters; long thin
  bodies get a fat proxy — override radius= downward if it matters.

### Trap GX-T13: grouped mobjects (Cube=VGroup) have EMPTY own .points
Bounding boxes must come from the family: vstack(sm.points for sm in
mob.get_family()) when mob.points is zero-size (PhysicsWorld.add does this).

## Lighting pillar explored (2026-12-11) — gxturbo/light.py
GX ships MORE lights than we'd used: PointLight (colored bulb, radius falloff),
SpotLight (cone + softness + shadows), EnvironmentLight (HDR panorama or
built-in studio; METALS MIRROR IT — Material(metallic=1, roughness<=0.08) is a
mirror ball). Measured (480p, 2-2.5 s clips, sandbox lavapipe): studio metals
25 s; night city w/ 3 PointLights + shadowed SpotLight 57 s; glass scene 22 s.
Recipes added: beam() visible god-ray cone (keep it UNLIT — no Material!);
make_glass() translucent+reflective look; make_metal() mirror/brushed.
Tips: set_stroke(width=0) on Spheres (wireframe otherwise); ONE EnvironmentLight
per scene; HONEST LIMIT: no refraction/transmission — glass look, not glass optics.
Night-neon frame is the best showcase visual so far (demo_light_night_neon.mp4).

### Trap GX-T14: transparent objects go BLACK against the void; close walls eat the camera
Two lessons from the first real commissioned scene (20 s table/beaker/globe):
(1) A translucent mesh over the empty black background renders as a dark "lid"
    (thin alpha over black = black). ALWAYS give glass something behind it —
    a backdrop room (big soft-grey walls + floor planes) or an HDR environment.
(2) Size that room to the CAMERA ORBIT, not the subject: walls at y=8 put the
    orbiting/zooming camera BEHIND them (whole frames of flat grey). Keep walls
    ~25 units out for a tabletop scene.
Camera journeys: set_camera_orientation + begin/stop_ambient_camera_rotation +
move_camera(phi,theta,zoom,frame_center,run_time) chain works exactly like CE.
Recipe lives in the scene file: beaker=tube mesh, water=inner tube+surface disc
(water opacity .5 reads better than glass .16), globe=make_glass(Sphere).
20 s 480p24 with EnvironmentLight+Sun+Point ~= 210 s sandbox.

### Trap GX-T15: z-fighting — coplanar faces SHIMMER (user-reported, confirmed)
Two faces at the exact same plane (water bottom disc at z=0 on beaker bottom at
z=0) make the rasterizer flip winners per frame -> crawling pixels. RULE: no two
faces ever share a plane; stagger by 4-16 mm scene units (vessel: glass bottom
+4mm over table, inner wall +14, liquid +16). gxturbo/props.py encodes it.

### Better glass (same engine, no refraction — that limit stands)
glass_vessel() in props.py: DOUBLE WALL (outer+inner shells stack alpha at the
silhouette -> edges read denser, the key real-glass cue), bright LIP ring at the
top edge (fresnel-ish sparkle), liquid + bright surface disc inside. For globes:
two concentric Spheres (r, r-0.06) same trick. User verdict on v1 glass: "actual
glass is not like that, but this type is also good" — v2 closes part of the gap.

## THE TWO-LANE RULE (user-driven, 2026-12-11): GX lane vs Blender lane
User demanded REAL material physics (refraction, IOR, "like Blender") for the
glass-table scene. That is ray-tracing: a rasterizer (GX) cannot do it, ever.
So the toolchain has two lanes, and scenes should be routed:
  GX lane      — huge animated worlds, crowds, physics motion, 10-60x cheaper.
  Blender lane — material physics: glass IOR 1.45/water 1.33 via Principled
                 Transmission, Cycles; sandbox CPU for probe stills (~35-70 s/frame
                 at 640x360/64smp), Colab T4 for animation (blender-colab-kit).
Same 20 s camera journey was rebuilt in bpy: /home/user/gx-upgrade/scene_table_blender.py
(+ saved .blend). Water-in-glass trick: water cylinder slightly OVERLAPS the
inner glass wall. Probes photo-real on first materials pass.

### Trap GX-T16: keyframed orbits cut the CHORD
Camera location keyframes at two orbit points interpolate along the straight
line BETWEEN them — mid-orbit the camera dives inside the subject. Insert a
keyframe every ~35-50 degrees of arc (both bpy and GX move_camera journeys).

## GX SELF-SUFFICIENCY push (user mandate: "everything inside GX, speed is why GX")
Found two hidden engine superpowers and packaged them (gxturbo/fx.py):
1. MeshMobject(texture=Camera): LIVE second-camera view on any mesh, per frame.
   lens_ball() = fake refraction: inverted behind-scene image inside a glass
   sphere (duck showed upside-down, pillars side-swapped — the real cue), at
   rasterizer speed (~10 s for a 0.5 s 480p clip incl. warmup; Cycles needed
   minutes/frame for the true version). v1: static-ish main camera (UV axes
   fixed at build; orbiting camera needs UV updater — future).
   Same tool = mirrors/portals/CCTV screens later.
2. camera.bloom + tone_mapping="agx" + exposure + ambient_occlusion:
   cinematic(scene.camera, bloom=.12) makes neon GLOW (night city, 1.6 s/12f).
Blender lane remains ONLY for true path-traced stills when the user wants them;
the mission is GX-native everything (user: "BLENDER প্রচুর সময় লাগে, তাই GX").

## fx v2 — UNIVERSAL (user: "api not reusable for any object" — correct, rebuilt)
lens_ball() is gone. The verbs now work on ANY MeshMobject:
    glassify(mob, scene)          # fake refraction on any shape
    screenify(mob, camera|image)  # any surface = live view / poster
    cinematic(scene.camera)       # bloom + AgX
Mechanics: _FxRig updater re-reads main camera phi/theta EVERY FRAME, re-aims
the texture Camera behind the object and recomputes UVs from the object's
bbox projected on the camera's right/up — so it survives orbiting cameras
(v1's breaker) and arbitrary shapes. Proof: Sphere + imported duck + vessel
tube all glassified by the same call, 3 s orbiting clip, 48 s sandbox
(3 live texture cameras + shadows). Strokes auto-zeroed.
Pattern for future fx: the API verb takes (mob, scene) — never builds its own
geometry. Same rig will drive mirrors/portals next.

## PHYSICS WALL (user mandate 2026-12-11: "full physics wall — gravity, motion,
## light ray & optics, energy, laws, shading")
Visual fakes are NOT enough for this user — he wants the actual LAWS computed.
Brick 1 — mechanics: PhysicsWorld (gravity/motion/collisions/forces). DONE.
Brick 2 — optics: gxturbo.optics.OpticsLab. REAL geometric optics on ANY mesh:
    lab = OpticsLab(scene)
    lab.add_glass(any_mesh, ior=1.52, dispersion=0.02)  # Snell + Cauchy
    lab.add_mirror(any_mesh)                            # law of reflection
    lab.add_screen(any_mesh)                            # absorber, rays stop
    lab.shoot(o, d) / shoot_white(o, d, n=7) / shoot_parallel(c, d, width, n)
  Möller–Trumbore vs mesh triangles; Snell, TIR, dispersion → prisms really
  make rainbows, ellipsoid lenses really focus, mirrors really obey θin=θout.
  Rays drawn as UNLIT thin cylinders (never set_material) → glow with bloom.
Brick 3 — energy: gxturbo.energy.EnergyMeter(world): .kinetic/.potential/.total
  (½mv², mgh over heroes+crowds) + .bars(scene) live KE/PE/E HUD bars.
Backlog bricks: waves/oscillation, electricity/magnetism field lines,
  thermodynamics, momentum visualizer, Kepler orbits.

### GX-T17 — register optics bodies BEFORE shooting
Rays are traced at shoot() time, not per frame. A mirror added after shoot()
is invisible to the ray (it passes straight through). Build + add_glass/
add_mirror/add_screen EVERYTHING, then shoot. (Cost: trace is instant;
re-shoot after moving a body by clearing lab.beams and shooting again.)

## GX-EEVEE LANE (user direction 2026-12-11: "Blender photoreal impossible &
## not needed; Eevee good but slow — I want FAST + realistic, built inside GX")
Rasterizer + clever tricks, like Eevee, hand-built per need. Shipped tricks:
  mirrorize(mob, scene)   # REAL planar reflection: texture cam = main cam
                          # mirrored about the plane; UVs = plane points
                          # projected by the mirrored cam (texture-v runs DOWN)
  glassify(mob, scene, ior=1.5, strength=0.35)   # v3: SCREEN-SPACE REFRACTION
                          # texture cam CO-LOCATED with main cam = invisibility
                          # baseline, then per-vertex normals bend UVs by
                          # (ior-1)*strength. Orbit/motion-proof via updater.
  plane_grid(x0,x1,y0,y1,z,nx,ny)  # dense floor for mirrors (see GX-T18)
Validated, not eyeballed: _screen_uv matches engine pixels to ±0.001 (marker-
sphere calibration, phi 72 & 108); mirror reflections land within ±0.003 of
exact mirror optics. Engine does NOT feedback-garbage a mesh textured by a
co-located camera — the mesh turns invisible (baseline for refraction).
Costs (sandbox CPU 480p24): mirror floor clip 71 s / 3 s; mirror + 2 glass
rigs + shadows 158 s / 3.2 s. Each live texture camera ≈ one extra scene
render per frame — budget them.
Glass caveat: SSR shows what's BEHIND in screen space — dress the scene (walls,
pillars); empty black background = black glass.

### GX-T18 — mirror/water planes need DENSE tessellation
UVs are computed per-vertex and interpolated per-triangle, but the projection
is projective, not affine: a 2-triangle floor shears reflections into diagonal
streaks. plane_grid(nx>=40) fixes it. (Calibration table proved it: quad floor
error up to 0.22 uv; 44x30 grid error 0.003.)

### Calibration method (reuse for any new screen-space trick)
Black scene + unlit colored marker spheres at known world points; render one
frame; blob-detect pixel centroids; compare with the formula's prediction.
Never ship a projection formula that hasn't passed this test.

## T4 numbers for the GX-Eevee lane (measured 2026-12-11, Tesla T4/Vulkan)
854x480@24: mirror floor 12.1 s (incl first-run warmup) / glass x2 + mirror
8.2 s (sandbox CPU: 71 / 158 s → ~6x / ~19x). 1920x1080 glass+mirror: 11.1 s
for a 3.2 s clip. Setup: colab kit flow (wheel + icd/egl manifests), adapter
MUST say DiscreteGpu/Vulkan.
### Colab CLI trap — client timeout ≠ job stopped
`colab exec` default gives up after 30 s of silence but the VM KEEPS RUNNING.
Re-sending the same exec starts a TWIN job: two renders fight for one GPU and
everything wedges (15+ min BUSY). Rule: always pass --timeout <long> up front;
if the client times out, PING with a tiny exec / `colab status` — never resend
the job; restart-kernel to clear a wedge.

## SCULTA pipeline (modeling tooth for the machine)
sculta (github wrong-nebula/sculta) = 1.2 MB Rust CSG/B-rep modeler, agent-
first. Zero-install: `npx -y sculta-3d eval --strict --out part.glb <<'EOF'`.
Get language: `sculta spec` (~485 tok) + `spec remesh|deform|curves|uv|scene`.
Proven chain: sculta .glb → gxturbo.load_model → glassify/make_metal/Physics.
gear(24, m=0.09, h=0.35, bore=0.5) → perfect involute gear.
Traps: (1) list concat `+` not supported in comprehension contexts ("expected
number") — build profiles differently; (2) cyl walls have NO vertical
subdivision → huge tall tris → glassify SSR goes blocky (GX-T18 relative);
fix with `| remesh(0.07) | smooth(40)` (Surface-Nets; leaves slight vertical
rib normals — acceptable 'fluted glass' look, or revolve a dense profile).
GPL-3.0: use as external tool only, never vendor its code into the kit.

## waterize — living water (GX-Eevee trick #3)
    pool = plane_grid(-12,12,-9,9,0,nx=72,ny=50)
    waterize(pool, scene, amp=0.07, wavelength=3.0, speed=1.2, wobble=0.05)
    pool._fx_rig.float_on(duck, drift=(0.25,0.1))   # anything rides the waves
Mechanics: REAL geometry waves (sum of 3 directional sines displaces vertices
every frame — mob.points IS writable per frame) + the mirror rig projection,
plus UVs wobbled by the analytic wave normals. float_on() samples the same
wave field, so floaters bob in sync with the surface.
Two moods, one verb (defaults = calm pond, fully deterministic):
    waterize(pool, scene)                                  # pond: 3 fixed sines
    waterize(pool, scene, seed=7, waves=7, choppy=0.7,
             amp=0.13, wavelength=2.4, speed=1.5)          # sea
seed=N → reproducible random spectrum (same seed = same water, like FFT-ocean
in miniature) with deep-water dispersion (omega ∝ sqrt(k): long waves faster).
choppy=0..1 → Gerstner horizontal pinch (sharp crests). float_on stays in
sync in both moods (same wave field).
Notes: water shows the mirrored SCENE — empty black sky = black water (dress
the far side or accept the night look). Dense grid required (GX-T18).
choppy shifts edge vertices sideways → pool rim goes jagged: make the grid
larger than the visible frame or hide the rim behind banks.
Designer gloss defaults (user-approved): mirrorize 0.90; waterize auto —
0.85 calm / 0.75 when choppy>0.4 (broken water scatters light). Override
with gloss=. Live mood ramp: rig.amp/.choppy/.gloss are plain floats —
an updater can raise a storm mid-shot (see video_windrise_pond.mp4,
calm->sea in one take, 6.5 s clip, 248 s sandbox).
Measured: 72x50 grid + duck + shadows, 4 s clip 480p = 131 s pond / 130 s sea.

### GX-T19 — AgX fades colors; texture cameras bypass main tone mapping (MEASURED)
User caught it by eye; pixel measurement confirmed. Duck texture true body
color RGB(255,207,0), saturation 1.0. Same frame, same lights:
  real duck under AgX     : RGB(183,160, 93)  sat 0.49   <- faded, blue veil
  reflection (no AgX)     : RGB(212,187, 53)  sat 0.75
  real duck, linear       : RGB(240,221, 53)  sat 0.78   <- closest to truth
Two consequences, both fixed:
  1. House style: cinematic() now defaults agx=False (vivid). Opt into
     agx=True only for harsh-light realism, knowing saturation drops ~35%.
  2. Mirror/water texture cameras now _sync_post() the MAIN camera's
     tone_mapping+exposure every frame, so object and reflection always
     speak the same colour language. gloss= (default 1.0) optionally dims
     reflections (cheap Fresnel) — user prefers full-bright.
Verification pattern: hue-mask the subject above/below the waterline, compare
mean RGB + HSV saturation against the texture's true color. Numbers, not eyes.

### storm= — the ONE-DIAL water (user-designed API)
    waterize(pool, scene, storm=0.0)   # 0 = glass mirror ... 1 = full storm
    rig.blow(1.0, over=2.6)            # smoothstep ramp, self-removing updater
    rig.storm = 0.4                    # or set it directly / from any updater
One 0..1 number drives amp/choppy/wobble/gloss together (_storm_params),
phase-continuous (wave set & speeds fixed at init), so live ramps never pop.
Mapping: amp .012->.152, choppy 0 (below .2) ->.85, gloss .90->.70.
Proof: video_storm_dial.mp4 — mirror -> storm -> calm in ONE take (7 s clip,
263 s sandbox 480p).

### fresnel= — view-angle reflection physics (Schlick), ON by default
    waterize(pool, scene)                # fresnel=0.38 (artistic floor)
    waterize(pool, scene, fresnel=0.02)  # pure-physics water
    waterize(pool, scene, fresnel=None)  # old constant-gloss behaviour
F = F0 + (1-F0)(1-cos0)^5, cos0 = camera view vs water normal, recomputed
every frame in _tick and multiplied into gloss via _sync_post. Straight-down
look -> F0 (water goes dark/transparent-ish), grazing look -> full mirror.
F0=0.38 default keeps the house vivid style (reflection never dies);
0.02 is real water. Composes with the storm dial (storm sets gloss, Fresnel
multiplies it). Proof: video_fresnel_water.mp4 — camera descends bird's-eye
-> grazing in one take; reflections wake up with the angle (7 s, 258 s sandbox).

### Sprint-1 "water truth" — clarity= / underwater= / sky_dome / pond_banks
    waterize(pool, scene, clarity=0.8, underwater=[bed, *pebbles, *fish, veil])
    sky_dome(scene, zenith="#122034", horizon="#c96f45")   # THIN (debt: Ward E)
    pond_banks(scene, x0, x1, y0, y1, top=0.25)            # THIN (debt: Ward G)
    rig.float_on(duck, ripple=0.5)                         # contact rings (THIN)
clarity: surface alpha = 1-clarity*(1-F) → R+T=1 split by ALPHA ONLY; texture
stays full-bright (multiplying F into exposure too = double-dim, measured muddy).
underwater=[]: engine hides the display-family from its texture camera, so
submerged objects added to the water's family can't block the mirrored view —
GX's answer to mirror-plane clipping. REQUIRED whenever geometry sits below
the water plane, else reflections go dark (bed blocks the mirrored eye).
set_opacity in _tick uses family=False (else underwater children fade too).
Vertex-colored meshes: MeshMobject(vertex_colors=) — Sphere's pipeline rejects
per-vertex fill ("Can't stretch array"). Dome: radius 30 (texture-cam far),
below-horizon dip 0.6 rad, gradient sin(a)^1.7 keeps dusk warmth low.
T4 @1080p30, 7 s: after 32.5 s / before 10.0 s (~15x vs sandbox est).

### Sprint-2 — World (Director) + Frustum Culling [gxturbo/world.py]
    world = World(scene); world.register_cullables(mobs)
    world.add_system("frustum", world.frustum_system, awake=False)
    world.attach(host); world.wake("frustum"); world.stats
Visibility = engine's own projection math (fx._screen_uv); hysteresis
margins in/out 1.1/1.45 kill add/remove churn; add/remove BATCHED.
Measured (T4 480p, 8078 objs): OFF 873 ms/frame -> ON 25 ms, drawn 402 (~35x).
LESSON: many-object scenes are CPU(Python)-bound — GPU gains need instancing.
Traps: register_cullables uses get_family() points (groups have empty .points);
HUD overlay = scene.add_fixed_in_frame_mobjects(t) (the property set is DERIVED
— mutating it does nothing); remove via camera._fixed_in_frame.pop(mob, None);
kernel caches gxturbo — colab restart-kernel after re-upload.
Render-budget rules: probe ladder 1-frame -> 3 s mini -> final 480p24 6–10 s;
ONE big render per sprint, announce estimate first; >60 s jobs = poll, never block.

## Sprint-2b — Instancing + measured U-curve (2026-10-05)
**API:** `bank=MeshBank(); bank.add(verts,tris,rgba)…; blocks=bank.build_blocks(B)` →
few MeshMobjects, same pixels. `fit_cost_model([(B,ms)...], n_tris)` → (c0,α,β);
`optimal_blocks(α,β,n_tris)` → B\*=(βT/2α)^(2/3). `CostMeter`: phase("build") ctx +
frame_tick() + report() — every wall second itemized.
**Measured (T4 480p24, 8078 obj / 114k tris):** naive OFF 726–873 ms; naive cull ON 25–54 ms;
instanced B\*=25 + cull **9.6 ms**; build 36.4 s → **0.5 s**. Fit: c0=3.1 ms, α=0.31 µs/blk,
β·T=0.09 ms → B\*=27; bottom is FLAT 1→1024 at this tri budget (bare boxes). With heavier
per-tri cost (T↑), the same fit pushes B\* up — refit per world class, not per scene.
**Traps:** (1) colab kernel caches *negative* import lookups — after extracting new dirs run
`importlib.invalidate_caches()`; (2) `colab upload` needs explicit REMOTE path arg;
(3) repeated `.render()` calls in one kernel are fine for SCENE re-exec (module unchanged);
(4) HUD Text: keep labels short / font ≤21 at 480p or the right side leaves the screen;
(5) merged blocks need no restart between B values — rebuild is 0.5 s, iterate freely.
**Sprint-2b addendum (HD):** at 1080p the per-frame floor jumps to ~40 ms (6× pixel
readback+encode), shrinking the *relative* python win — 480p 9.6 ms vs 1080p 44 ms for the
same instanced scene. Trap: colab kernel namespace does NOT persist between `colab exec`
calls — print everything you need, or re-derive from file mtimes/timestamps.
**Tick economy (sprint-2b):** `m.config.simulation_rate` defaults to 60 — at fps=24 every
written frame pays 2.5 updater ticks. Static/slow scenes: set simulation_rate=fps → 9-s
480p solo render fell 14.2→6.8 s. Physics-heavy scenes: keep higher (bigger dt = less
accuracy). 1080p stays ~24 s: per-written-frame readback+x264 (~80 ms) dominates — the
next Ward-A hunt is NVENC/readback diet, ticks won't help there.

## Sprint-3 — ParticleWorld (Ward E mother-machine, 2026-10-05)
**API:** `pw=ParticleWorld(scene, n_max, emit_rate, nozzle, life, buoy, cool, drag, swirl,
grow, size0, color, alpha0)`; `pw.add_field(name, fn(pos,vel,t)->acc, awake)` (+wake/sleep);
per tick `pw.step(dt)`; per frame `pw.draw(right, up)` with axes from fx._cam_state;
`pw.stats` -> alive/cap/ms. ONE MeshMobject of billboard quads; dead slots collapse (alpha 0,
size 0) so topology never changes.
**Measured (T4):** physics 2.7-3.3 ms/tick @1500 alive (numpy, 48 Hz sim); 8-s 480p24 video
renders in 23.1 s. CurlNoise: analytic curl of sine-sum psi -> numerical div ~1e-11.
**Traps:** (1) `paint.but(fill=X)` freezes X read-only — ALWAYS pass `.copy()`;
(2) vertex RGBA lives in `mob.paint`; update via `mob.paint = mob.paint.but(fill=...)`;
(3) first ~10 ticks ~150 ms (shader warmup for alpha-blended mesh) — ignore in medians;
(4) updaters tick at simulation_rate (48), not frame_rate (24): budget step cost per TICK.
**Sprint-3b:** ParticleWorld grew `nozzle_b` (line/area emitter), `floor`+`slump`
(gravity-current proxy), `v0_dir`. Three-smokes presets: chulha buoy+2.2 | wildfire
buoy+5 line | dry-ice buoy−1.8 floor. **BIG GX LAWS (measured):** (1) rendering happens
per WRITTEN frame — sim ticks are render-free; (2) transparent OVERDRAW is the monster:
cost ∝ covered pixels × layers (a dense quad-cloud made 480p frames cost 3 s; thinning
quads gave 13×: 248→19 s). Keep smoke quads small/sparse; real cure = textured puff
impostors (uvs+texture exist on MeshMobject) — debt. CuPy court #1: numpy fine to 20k
particles (11.7 ms/tick CPU) — adjourned with evidence.

## Sprint-4: puff impostor (the overdraw medicine, PAID)
ParticleWorld(impostor=True, puff_cells=2, puff_res=128, spin=0.6):
puff_atlas() bakes fBm-gnawed soft puffs; per-slot atlas cell (static UVs),
per-slot spin; tint is baked INTO the atlas because a MeshMobject texture
REPLACES vertex RGB (measured: brown wildfire rendered white) while vertex
ALPHA still multiplies (fade works). Measured T4 480p24, same three-smokes
scene/seeds: classic 53.7 s (110.5 ms/fr) -> impostor 9.2 s (18.5 ms/fr),
5.8x, real-time for a 9.25 s clip. Scene knobs: n_max/6, size0*2.8,
alpha0*1.6. Trap: colab kernel keeps --env values from EARLIER execs —
always pass PROBE/IMPOSTOR explicitly on every exec.

## Sprint-5: the NVENC trial — x264 ACQUITTED (measured)
gxturbo/nvenc.py NvencSink: render(video=None, frames=sink) -> frame.pixels()
-> ffmpeg h264_nvenc pipe (writer thread; runtime-probe fallback to libx264 —
`-encoders` listing h264_nvenc does NOT prove it runs: GPU-less boxes die
with 'Cannot load libcuda', probe with a real tiny encode).
T4 1080p24 full impostor scene: builtin x264 medium 48.7 ms/sim-fr =
ultrafast 48.6 -> encoder is NOT the wall (Rust pipeline overlaps encode).
NVENC hook 58.4: the python frames-hook costs ~+10 ms/sim-fr (blocking
pixels() readback on the render thread). Laws: compare encoders only on WARM
runs (driver shader cache persists across processes); the 1080p wall is the
pixel pipeline (draw+readback). Keep NvencSink for CPU-offload needs only.

## Sprint-6 (Ward B): shadows are cheap, sky domes are shadow monsters
Measured T4 480p: SunLight(shadows=True) costs only ~+2.8 ms/fr. BUT the
shadow pass treats EVERY mesh as a caster — even an unlit sky dome: a full
dome + sun shadows = the whole world goes black (static or moving sun).
Recipe "north-band sky": band azi 0..180deg (camera on the south side),
alt -31..41deg, r=16, ground corners INSIDE r*cos(dip) (outside corners get
a wall-shadow sheet). Keep the sun >=50deg elevation. Other laws: fixed-in-
frame mobjects are outside the scene (unlit, no shadows — HUD safe);
EnvironmentLight does NOT draw a background; light.intensity/light_color/
toward are read LIVE every frame (animate lights by mutating attributes).
Volumetric shaft: cone mesh with VERTEX-alpha fade (apex dense -> rim ~0)
+ impostor dust in the beam. 12-s day->dusk->night demo: 480p in 4.8 s,
1080p in 19.1 s (Eevee reference: ~8.4 min).

### Sprint-6 fix session (sp7) — two laws every agent must know
1. **Impostor particles ARE shadow casters.** The shadow depth pass ignores alpha: every particle quad is an opaque caster. Dust born near a shadowed SpotLight's apex paints giant black jagged "teeth" on lit walls; even mid-beam dust leaves 1:1 ragged shadows. There is NO per-mobject cast switch in manimgx 0.1.1 ⇒ shadowed spot + beam dust is impossible — pick one (we ship SPOTSH=0, dust on; the day-time sun shadows are untouched). Proven by 5-step elimination: sky-band, softness, trees, beam cone all acquitted (identical jaggies, fixed seed made the pattern reproducible); DUST=0 instantly clean.
2. **Spot shadow maps are frustum-fit, not world-fit.** Sky-band size does not change spot shadow resolution (SKY=0 vs SKY=1 identical). Softness won't hide impostor-caster teeth.
3. **Still-watch law: 1 still per second (ffmpeg fps=1 + tile contact sheet), not 3 hand-picked stills.** A rotating camera sees past shrunken geometry edges at moments your 3 stills missed (floating-island bug). Geometry margins must hold for the whole orbit: ground 44×34 needs RSKY=36 (corner-law: half-diag 27.8 < 36·cos(0.55)=30.7).
