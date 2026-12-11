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


class _MirrorRig:
    """Planar reflection: texture camera = main camera mirrored about a plane;
    plane UVs = main-camera screen coords, u-flipped (exact for plane points)."""

    def __init__(self, mob, scene, plane_z):
        self.mob, self.scene, self.z0 = mob, scene, float(plane_z)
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


def mirrorize(mob, scene, plane_z=None, gloss=0.85, tint=None):
    """ANY horizontal MeshMobject becomes a REAL planar mirror / water /
    wet floor: it shows the live mirrored view of the scene (Eevee's planar
    reflection trick), camera-orbit-proof. plane_z defaults to the mesh's z."""
    pts = np.asarray(mob.points)
    z0 = float(pts[:, 2].mean()) if plane_z is None else float(plane_z)
    rig = _MirrorRig(mob, scene, z0)
    if hasattr(mob, "set_stroke"):
        mob.set_stroke(width=0)
    mob.paint = mob.paint.but(texture=rig.cam2)
    if tint is not None:
        mob.set_fill(tint)
    mob._fx_rig = rig
    return mob


def cinematic(camera, bloom=0.1, agx=True, exposure=1.0, ao=0.0):
    """One-liner post look: glow + filmic tone mapping on the scene camera."""
    camera.bloom = bloom
    if agx:
        camera.tone_mapping = "agx"
    camera.exposure = exposure
    if ao:
        camera.ambient_occlusion = ao
    return camera
