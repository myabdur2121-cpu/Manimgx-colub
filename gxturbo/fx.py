"""gxturbo.fx v2 — UNIVERSAL rasterizer-speed fakes of ray-traced looks.

Engine superpowers used:
  - MeshMobject texture can be a live Camera (redrawn every frame)
  - mob.uvs is writable per frame; scene.camera exposes phi/theta trackers
  - camera post attrs: bloom / tone_mapping / exposure / ambient_occlusion

API (works on ANY MeshMobject — imported models, spheres, vessels, blobs):
    glassify(mob, scene)        # object fakes refraction: inverted behind-view
    screenify(mob, cam=Camera)  # object surface = live view / image (TV, portal)
    cinematic(scene.camera)     # bloom + AgX one-liner
Camera-proof: an updater re-reads the MAIN camera's phi/theta every frame and
re-aims the texture camera + recomputes UVs, so orbiting cameras keep the look.
Classic grouped mobjects (Cube=VGroup) are not meshes — convert or wrap them.
"""
import numpy as np
import manimgx as m


def _axes_from(phi, theta):
    """Main camera's view direction (toward target), right and up, world-space."""
    off = np.array([np.sin(phi) * np.cos(theta),
                    np.sin(phi) * np.sin(theta),
                    np.cos(phi)])                 # target -> camera
    view = -off                                   # camera -> target
    right = np.array([np.cos(theta + np.pi / 2), np.sin(theta + np.pi / 2), 0.0])
    up = np.cross(right, view)
    up /= max(np.linalg.norm(up), 1e-9)
    return view, right, up


class _FxRig:
    def __init__(self, mob, scene, depth, squeeze, zoom, invert):
        self.mob, self.scene = mob, scene
        self.depth, self.squeeze, self.invert = depth, squeeze, invert
        pts = np.asarray(mob.points)
        self.center = (pts.max(0) + pts.min(0)) / 2
        self.cam2 = m.Camera(three_d=True, phi=scene.camera.phi_tracker.get_value(),
                             theta=scene.camera.theta_tracker.get_value(), zoom=zoom)
        self._apply(force=True)
        mob.add_updater(lambda mo, dt: self._apply())

    def _apply(self, force=False):
        cam = self.scene.camera
        phi = cam.phi_tracker.get_value()
        theta = cam.theta_tracker.get_value()
        view, right, up = _axes_from(phi, theta)
        pts = np.asarray(self.mob.points)
        c = (pts.max(0) + pts.min(0)) / 2
        rel = pts - c
        pu, pv = rel @ right, rel @ up
        wu = max(pu.max() - pu.min(), 1e-9); wv = max(pv.max() - pv.min(), 1e-9)
        s = -1.0 if self.invert else 1.0
        self.mob.uvs = np.column_stack([0.5 + s * pu / wu * 2 * self.squeeze * 0.5,
                                        0.5 - s * pv / wv * 2 * self.squeeze * 0.5])
        # aim the texture camera at the zone behind the object
        self.cam2.phi_tracker.set_value(phi)
        self.cam2.theta_tracker.set_value(theta)
        self.cam2.frame.move_to(c + view * self.depth)


def _vertex_normals(pts, tris):
    """Per-vertex normals, area-weighted (recomputed per frame: orbit/move-proof)."""
    a, b, c = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
    fn = np.cross(b - a, c - a)
    n = np.zeros_like(pts)
    for k in range(3):
        np.add.at(n, tris[:, k], fn)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    ln[ln < 1e-12] = 1.0
    return n / ln


class _GlassRig:
    """Eevee-style screen-space refraction: a texture camera co-located with
    the MAIN camera makes the mesh 'invisible' (validated pixel-perfect), then
    per-vertex normals bend the sampled UVs by (ior-1)*strength — the real
    visual cue of glass. Updates every frame: camera-orbit and motion proof."""

    def __init__(self, mob, scene, ior, strength):
        self.mob, self.scene = mob, scene
        self.k = (float(ior) - 1.0) * float(strength)
        self.tris = np.asarray(mob.triangles, int).reshape(-1, 3)
        self.cam2 = m.Camera(three_d=True)
        self._apply()
        mob.add_updater(lambda mo, dt: self._apply())

    def _apply(self):
        cam = self.scene.camera
        # co-locate the texture camera with the main camera
        for t in ("phi", "theta", "gamma", "zoom", "focal_distance"):
            getattr(self.cam2, t + "_tracker").set_value(
                getattr(cam, t + "_tracker").get_value())
        self.cam2.frame.move_to(cam.frame.get_center())
        pts = np.asarray(self.mob.points, float)
        uv = _screen_uv(pts, self.cam2, tex=True)
        _, view, right, up, _, _, _, _, _ = _cam_state(cam)
        n = _vertex_normals(pts, self.tris)
        uv[:, 0] -= self.k * (n @ right)
        uv[:, 1] += self.k * (n @ up)          # texture v runs down
        self.mob.uvs = uv


def glassify(mob, scene, ior=1.5, strength=0.35,
             roughness=0.05, reflectance=0.95, tint=None):
    """ANY MeshMobject becomes believable glass: it shows the scene behind it,
    bent by its own surface normals (screen-space refraction, Eevee's trick).
    ior sets how strongly the view bends; strength scales the effect."""
    rig = _GlassRig(mob, scene, ior, strength)
    if hasattr(mob, "set_stroke"):
        mob.set_stroke(width=0)
    mob.paint = mob.paint.but(texture=rig.cam2)
    mob.set_material(m.Material(roughness=roughness, reflectance=reflectance))
    if tint is not None:
        mob.set_fill(tint)
    mob._fx_rig = rig
    return mob


def screenify(mob, camera=None, image=None, scene=None, unlit=True):
    """ANY MeshMobject becomes a live screen (camera=) or a poster (image=).
    With scene= given, UVs follow the main camera (billboard mapping); else
    UVs are a one-time flat map of the mesh's current silhouette."""
    if camera is None and image is None:
        raise ValueError("give camera= (live) or image= (static RGBA array)")
    src = camera if camera is not None else image
    if scene is not None:
        rig = _FxRig(mob, scene, depth=0.0, squeeze=1.0, zoom=1.0, invert=False)
        if camera is not None:
            rig.cam2 = camera              # show THIS view, follow main cam UVs only
        mob._fx_rig = rig
    else:
        pts = np.asarray(mob.points)
        c = (pts.max(0) + pts.min(0)) / 2
        rel = pts - c
        ext = np.where(pts.ptp(0) > 1e-9, pts.ptp(0), 1.0)
        flat = rel / ext
        mob.uvs = np.column_stack([0.5 + flat[:, 0], 0.5 - flat[:, 2]])
    mob.paint = mob.paint.but(texture=src)
    if not unlit:
        mob.set_material(m.Material(roughness=0.4))
    return mob



def _cam_state(cam):
    """Main camera's pose: position, view, right, up, focal, zoom, frame center."""
    phi = cam.phi_tracker.get_value()
    theta = cam.theta_tracker.get_value()
    fd = cam.focal_distance_tracker.get_value()
    zoom = cam.zoom_tracker.get_value()
    C = np.asarray(cam.frame.get_center(), float)
    view, right, up = _axes_from(phi, theta)
    P = C - view * fd                       # camera position (behind target)
    return P, view, right, up, fd, zoom, C, phi, theta


def _screen_uv(pts, cam, tex=False):
    """Perspective-project world points into the camera's screen, as 0..1 UV.
    Validated pixel-perfect vs the engine (calibration spheres, phi 72 & 108).
    tex=True returns TEXTURE convention (v runs DOWN the image)."""
    P, view, right, up, fd, zoom, C, _, _ = _cam_state(cam)
    W = m.config.frame_width
    H = m.config.frame_height
    w = np.asarray(pts, float) - P
    t = np.maximum(w @ view, 1e-6)          # depth along view
    x = (w @ right) / t * fd * zoom
    y = (w @ up) / t * fd * zoom
    v = 0.5 - y / H if tex else 0.5 + y / H
    return np.column_stack([0.5 + x / W, v])


def _sync_post(cam2, main, gloss=1.0):
    """Texture cameras bypass the main camera's tone mapping (GX-T19) — copy
    main's tone_mapping/exposure so object and reflection match; gloss<1
    optionally dims the reflection (cheap Fresnel)."""
    try:
        cam2.tone_mapping = getattr(main, "tone_mapping", "linear")
        cam2.exposure = getattr(main, "exposure", 1.0) * gloss
    except Exception:
        pass


class _MirrorRig:
    """Planar reflection: texture camera = main camera mirrored about a plane;
    plane UVs = main-camera screen coords, u-flipped (exact for plane points)."""

    def __init__(self, mob, scene, plane_z, gloss=1.0):
        self.mob, self.scene, self.z0 = mob, scene, float(plane_z)
        self.gloss = float(gloss)
        cam = scene.camera
        self.cam2 = m.Camera(three_d=True,
                             phi=cam.phi_tracker.get_value(),
                             theta=cam.theta_tracker.get_value())
        self._apply()
        mob.add_updater(lambda mo, dt: self._apply())

    def _apply(self):
        cam = self.scene.camera
        P, view, right, up, fd, zoom, C, phi, theta = _cam_state(cam)
        # mirror the camera pose about plane z = z0
        Cm = C.copy(); Cm[2] = 2 * self.z0 - Cm[2]
        self.cam2.phi_tracker.set_value(np.pi - phi)
        self.cam2.theta_tracker.set_value(theta)
        self.cam2.zoom_tracker.set_value(zoom)
        self.cam2.focal_distance_tracker.set_value(fd)
        self.cam2.frame.move_to(Cm)
        _sync_post(self.cam2, cam, self.gloss)
        # exact: project plane points with the MIRRORED camera's own axes,
        # in texture convention (image v runs down)
        self.mob.uvs = _screen_uv(np.asarray(self.mob.points), self.cam2, tex=True)


def plane_grid(x0, x1, y0, y1, z=0.0, nx=40, ny=28):
    """Densely tessellated horizontal plane — use for mirrorize/water floors.
    (UVs are per-vertex; a 2-triangle quad shears the reflection — GX-T18.)"""
    xs = np.linspace(x0, x1, nx); ys = np.linspace(y0, y1, ny)
    X, Y = np.meshgrid(xs, ys)
    v = np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, float(z))])
    t = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a = j * nx + i; b = a + 1; c = a + nx; d = c + 1
            t += [[a, b, c], [b, d, c]]
    return m.MeshMobject(v, np.array(t))


def mirrorize(mob, scene, plane_z=None, gloss=0.9, tint=None):
    """ANY horizontal MeshMobject becomes a REAL planar mirror / water /
    wet floor: it shows the live mirrored view of the scene (Eevee's planar
    reflection trick), camera-orbit-proof. plane_z defaults to the mesh's z."""
    pts = np.asarray(mob.points)
    z0 = float(pts[:, 2].mean()) if plane_z is None else float(plane_z)
    rig = _MirrorRig(mob, scene, z0, gloss=gloss)
    if hasattr(mob, "set_stroke"):
        mob.set_stroke(width=0)
    mob.paint = mob.paint.but(texture=rig.cam2)
    if tint is not None:
        mob.set_fill(tint)
    mob._fx_rig = rig
    return mob



class _WaterRig:
    """Real moving waves (sum of 3 directional sines displaces the vertices)
    + planar reflection whose UVs wobble with the wave normals."""

    def __init__(self, mob, scene, z0, amp, wavelength, speed, direction, wobble,
                 seed=None, n_waves=None, choppy=0.0, gloss=1.0, fresnel=0.38,
                 clarity=0.55):
        self.mob, self.scene, self.z0 = mob, scene, float(z0)
        self.amp, self.wobble, self.t = float(amp), float(wobble), 0.0
        self.choppy = float(choppy)
        self.gloss = float(gloss)
        # Fresnel floor: None/0 = constant gloss; 0.38 artistic (reflection
        # never dies, house style); 0.02 = pure-physics water (Schlick F0).
        self.f0 = None if not fresnel else float(fresnel)
        # clarity: 0 = opaque surface (old look); 1 = full R+T=1 physics.
        # Per frame: opacity = 1 - clarity*(1-F)  (steep look -> see bottom,
        # grazing look -> solid mirror). Needs fresnel on to vary with angle.
        self.clarity = float(clarity)
        self.emitters = []   # contact ripples: (get_xy, rel_amp, k, w, decay)
        self.base = np.asarray(mob.points, float).copy()
        d = np.asarray(direction, float)[:2]
        d = d / max(np.linalg.norm(d), 1e-9)
        rot = lambda a: np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        k0 = 2 * np.pi / float(wavelength)
        if seed is None:
            # calm pond: 3 fixed interfering sines (deterministic, no RNG)
            self.waves = [(d,             k0,       0.55, speed * k0,        0.0),
                          (rot(0.72) @ d, k0 * 1.8, 0.30, speed * k0 * 1.25, 0.0),
                          (rot(-0.9) @ d, k0 * 3.1, 0.15, speed * k0 * 1.6,  0.0)]
        else:
            # sea spectrum: n random-but-reproducible waves (same seed = same water)
            rng = np.random.default_rng(int(seed))
            n = int(n_waves or 7)
            waves = []
            for _ in range(n):
                dxy = rot(rng.uniform(-1.25, 1.25)) @ d
                k = k0 * np.exp(rng.uniform(0.0, 1.45))      # 1x..~4.3x shorter
                share = (k0 / k) ** 1.1 * rng.uniform(0.7, 1.3)  # long waves taller
                # deep-water dispersion: phase speed ∝ 1/sqrt(k) → ω ∝ sqrt(k)
                w = speed * k0 * np.sqrt(k / k0) * rng.uniform(0.92, 1.1)
                waves.append([dxy, k, share, w, rng.uniform(0, 2 * np.pi)])
            tot = sum(wv[2] for wv in waves)
            self.waves = [(wv[0], wv[1], wv[2] / tot, wv[3], wv[4]) for wv in waves]
        cam = scene.camera
        self.cam2 = m.Camera(three_d=True,
                             phi=cam.phi_tracker.get_value(),
                             theta=cam.theta_tracker.get_value())
        self._tick(0.0)
        mob.add_updater(lambda mo, dt: self._tick(dt))

    def field(self, x, y):
        """Wave height z and x/y slope at points (vectorized)."""
        z = np.zeros_like(x); dzx = np.zeros_like(x); dzy = np.zeros_like(x)
        for dxy, k, share, w, ph0 in self.waves:
            ph = k * (x * dxy[0] + y * dxy[1]) - w * self.t + ph0
            a = self.amp * share
            z += a * np.sin(ph)
            c = a * k * np.cos(ph)
            dzx += c * dxy[0]; dzy += c * dxy[1]
        for get_xy, rel, kc, wc, decay in self.emitters:
            ex, ey = get_xy()
            dx = x - ex; dy = y - ey
            r = np.sqrt(dx * dx + dy * dy) + 1e-9
            env = np.exp(-r / decay)
            ph = kc * r - wc * self.t
            ac = min(self.amp * rel, 0.035)
            z += ac * env * np.sin(ph)
            dzr = ac * env * (kc * np.cos(ph) - np.sin(ph) / decay)
            dzx += dzr * dx / r; dzy += dzr * dy / r
        return z, dzx, dzy

    def height(self, x, y):
        z, _, _ = self.field(np.asarray([float(x)]), np.asarray([float(y)]))
        return self.z0 + float(z[0])

    def _tick(self, dt):
        self.t += dt
        cam = self.scene.camera
        P, view, right, up, fd, zoom, C, phi, theta = _cam_state(cam)
        pts = self.base.copy()
        z, dzx, dzy = self.field(pts[:, 0], pts[:, 1])
        pts[:, 2] = self.z0 + z
        if self.choppy:
            # Gerstner-style horizontal pinch: crests sharpen, troughs flatten
            for dxy, k, share, w, ph0 in self.waves:
                ph = k * (self.base[:, 0] * dxy[0] + self.base[:, 1] * dxy[1]) \
                     - w * self.t + ph0
                q = self.choppy * self.amp * share
                pts[:, 0] += q * dxy[0] * np.cos(ph)
                pts[:, 1] += q * dxy[1] * np.cos(ph)
        self.mob.points = pts
        # mirrored camera about the MEAN plane
        Cm = C.copy(); Cm[2] = 2 * self.z0 - Cm[2]
        self.cam2.phi_tracker.set_value(np.pi - phi)
        self.cam2.theta_tracker.set_value(theta)
        self.cam2.zoom_tracker.set_value(zoom)
        self.cam2.focal_distance_tracker.set_value(fd)
        self.cam2.frame.move_to(Cm)
        F = self._fresnel_f(view)
        if self.clarity:
            # R+T split by ALPHA alone: out = a*refl + (1-a)*bottom, a = 1-clarity*(1-F).
            # Texture stays full-bright (gloss only) — multiplying F in too would
            # double-dim the reflection (measured: grazing sky went muddy).
            _sync_post(self.cam2, cam, self.gloss)
            try:
                self.mob.set_opacity(1.0 - self.clarity * (1.0 - F), family=False)
            except Exception:
                pass
        else:
            _sync_post(self.cam2, cam, self.gloss * F)
        uv = _screen_uv(pts, self.cam2, tex=True)
        # wave normal n = (-dzx, -dzy, 1)/|..| → lateral part wobbles the UVs
        n = np.column_stack([-dzx, -dzy, np.ones(len(pts))])
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        uv[:, 0] += self.wobble * (n @ right)
        uv[:, 1] -= self.wobble * (n @ up)
        self.mob.uvs = uv

    def _fresnel_f(self, view):
        """Schlick: F = F0 + (1-F0)(1-cos0)^5, cos0 = view vs water normal (z).
        Looking straight down -> F0 (weak mirror); grazing look -> 1.0.
        Real water F0=0.02; default 0.38 keeps the house full-bright look."""
        if self.f0 is None:
            return 1.0
        c = min(1.0, abs(float(view[2])))
        return min(1.0, self.f0 + (1.0 - self.f0) * (1.0 - c) ** 5)

    @property
    def storm(self):
        return getattr(self, "_storm", 0.0)

    @storm.setter
    def storm(self, k):
        self._storm = min(1.0, max(0.0, float(k)))
        self.amp, self.choppy, self.wobble, self.gloss = _storm_params(self._storm)

    def blow(self, target, over=3.0):
        """Smoothly turn the storm dial to `target` across `over` seconds
        (ease-in-out). Installs a self-removing updater on the water mesh."""
        start, t = self.storm, {"v": 0.0}
        target = min(1.0, max(0.0, float(target)))

        def upd(mo, dt=0.0):
            t["v"] += dt
            u = min(1.0, t["v"] / max(over, 1e-6))
            e = u * u * (3 - 2 * u)            # smoothstep
            self.storm = start + (target - start) * e
            if u >= 1.0:
                mo.remove_updater(upd)
            return mo
        self.mob.add_updater(upd)
        return self

    def float_on(self, mob, bob=1.0, drift=None, ripple=0.35):
        """Make ANY mobject ride the waves at its own (x, y).
        ripple>0 adds damped circular contact waves around the floater
        (THIN version — real wake physics is Ward-D debt)."""
        if ripple:
            self.emitters.append((lambda mb=mob: (mb.get_center()[0],
                                                  mb.get_center()[1]),
                                  float(ripple), 7.0, 4.5, 2.2))
        base_z = None
        def upd2(mo, dt=0.0):
            nonlocal base_z
            c = mo.get_center()
            if base_z is None:
                base_z = c[2] - self.height(c[0], c[1])
            dz = (base_z + self.height(c[0], c[1])) - c[2]
            mo.shift([0.0, 0.0, dz])
            if drift is not None:
                mo.shift([drift[0] * dt, drift[1] * dt, 0.0])
            return mo
        mob.add_updater(upd2)
        return mob


def sky_dome(scene, zenith="#122034", horizon="#c96f45", radius=30,
             nu=40, nv=14, below=0.6):
    """THIN sky (debt: Ward-E Rayleigh day-night dial). Gradient dome built as
    a MeshMobject with per-vertex colors; dips `below` radians under the
    horizon so no gap shows. Water/mirrors reflect it like any scene object."""
    import numpy as _np
    alts = _np.linspace(-below, _np.pi / 2, nv)
    azis = _np.linspace(0, 2 * _np.pi, nu, endpoint=False)
    V, C = [], []
    ch = _np.array(m.color_to_rgb(horizon), float)
    cz = _np.array(m.color_to_rgb(zenith), float)
    for a in alts:
        t = max(0.0, _np.sin(a)) ** 1.7          # 0 দিগন্ত -> 1 মাথা (উষ্ণতা উঁচুতে টিকে)
        col = (1 - t) * ch + t * cz
        for b in azis:
            V.append([radius * _np.cos(a) * _np.cos(b),
                      radius * _np.cos(a) * _np.sin(b),
                      radius * _np.sin(a)])
            C.append([col[0], col[1], col[2], 1.0])
    T = []
    for r in range(nv - 1):
        for c in range(nu):
            c2 = (c + 1) % nu
            i0, i1 = r * nu + c, r * nu + c2
            j0, j1 = (r + 1) * nu + c, (r + 1) * nu + c2
            T += [[i0, j0, i1], [i1, j0, j1]]     # ভেতর-মুখী winding
    dome = m.MeshMobject(_np.array(V, float), _np.array(T, int),
                         vertex_colors=_np.array(C, float),
                         fill_opacity=1.0, stroke_width=0.0)
    scene.add(dome)
    return dome


def pond_banks(scene, x0, x1, y0, y1, top=0.25, extent=26,
               soil="#4a3b28", ground="#2c3b24"):
    """THIN pond banks (debt: Ward-G real terrain). Four ground slabs around
    the water rect; inner edges overlap the water rim (hides the choppy-trap
    jagged edge). Water plane itself should span x0..x1, y0..y1."""
    slabs = []
    rects = [(-extent, x0 + 0.4, -extent, extent),      # west
             (x1 - 0.4, extent, -extent, extent),       # east
             (x0, x1, y1 - 0.4, extent),                # north
             (x0, x1, -extent, y0 + 0.4)]               # south
    for (a, b, c, d) in rects:
        g = m.Cube(side_length=1).set_fill(ground, opacity=1)
        g.set_material(m.Material(roughness=0.95))
        g.set_stroke(width=0)
        g.stretch(max(b - a, 0.01), 0); g.stretch(max(d - c, 0.01), 1)
        g.stretch(top + 0.55, 2)
        g.move_to([(a + b) / 2, (c + d) / 2, (top - 0.55) / 2])
        scene.add(g); slabs.append(g)
    # soil lip right at the waterline (slightly lower, darker)
    for (a, b, c, d) in [(x0 - 0.0, x0 + 0.55, y0, y1), (x1 - 0.55, x1, y0, y1),
                         (x0, x1, y1 - 0.55, y1), (x0, x1, y0, y0 + 0.55)]:
        g = m.Cube(side_length=1).set_fill(soil, opacity=1)
        g.set_material(m.Material(roughness=1.0))
        g.set_stroke(width=0)
        g.stretch(max(b - a, 0.01), 0); g.stretch(max(d - c, 0.01), 1)
        g.stretch(top * 0.6 + 0.3, 2)
        g.move_to([(a + b) / 2, (c + d) / 2, (top * 0.6 - 0.3) / 2 + 0.02])
        scene.add(g); slabs.append(g)
    return slabs


def _storm_params(k):
    """One 0..1 dial -> matched wave+reflection character.
    0 = glass mirror pond, 1 = full storm. Phase-continuous (safe to ramp
    live): touches amp/choppy/wobble/gloss only, never the wave set/speeds."""
    k = min(1.0, max(0.0, float(k)))
    amp    = 0.012 + 0.14 * k ** 1.3
    choppy = 0.0 if k < 0.2 else 0.85 * (k - 0.2) / 0.8
    wobble = 0.02 + 0.08 * k
    gloss  = 0.90 - 0.20 * k          # rougher water scatters -> dimmer mirror
    return amp, choppy, wobble, gloss


def waterize(mob, scene, plane_z=None, amp=0.06, wavelength=2.8, speed=1.1,
             direction=(1.0, 0.35), wobble=0.045,
             seed=None, waves=None, choppy=0.0, gloss=None, storm=None,
             fresnel=0.38, clarity=0.55, underwater=None):
    """ANY dense horizontal plane mesh becomes living water: geometric waves
    (3 directional sines) + planar reflection that wobbles with the wave
    normals. Use plane_grid(...) for the mesh (GX-T18). Returns the mob;
    mob._fx_rig.float_on(duck) makes things ride the waves.
    Default = calm pond (3 fixed sines). seed=N → sea spectrum: `waves` (6-8)
    random-but-reproducible components with deep-water dispersion (long waves
    travel faster). choppy=0..1 → Gerstner crest sharpening."""
    pts = np.asarray(mob.points)
    z0 = float(pts[:, 2].mean()) if plane_z is None else float(plane_z)
    if storm is not None:                   # the one-dial mode
        seed = 3 if seed is None else seed
        waves = 7 if waves is None else waves
    if gloss is None:                       # designer defaults (user-approved):
        gloss = 0.75 if choppy > 0.4 else 0.85  # broken water scatters more
    rig = _WaterRig(mob, scene, z0, amp, wavelength, speed, direction, wobble,
                    seed=seed, n_waves=waves, choppy=choppy, gloss=gloss,
                    fresnel=fresnel, clarity=clarity)
    if hasattr(mob, "set_stroke"):
        mob.set_stroke(width=0)
    mob.paint = mob.paint.but(texture=rig.cam2)
    if underwater:
        # submerged objects join the water's family: the reflection camera
        # hides the display family (engine rule), so they can't block the
        # mirrored view — yet the main camera still draws them normally.
        for uw in underwater:
            mob.add(uw)
    if storm is not None:
        rig.storm = storm
    mob._fx_rig = rig
    return mob


def cinematic(camera, bloom=0.1, agx=False, exposure=1.0, ao=0.0):
    """One-liner post look: glow (+ optional AgX filmic tone mapping).
    House style = agx=False: measured on the duck (GX-T19), AgX drops the
    body saturation 0.78 -> 0.49 and lifts blue 53 -> 93 (grey veil). Use
    agx=True only for harsh-light realistic scenes, knowing colors mute."""
    camera.bloom = bloom
    if agx:
        camera.tone_mapping = "agx"
    camera.exposure = exposure
    if ao:
        camera.ambient_occlusion = ao
    return camera
