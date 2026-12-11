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


def glassify(mob, scene, depth=2.5, squeeze=0.92, zoom=2.0,
             roughness=0.05, reflectance=0.9, tint=None):
    """ANY MeshMobject fakes refraction: its surface shows the scene BEHIND it,
    inverted (the lens cue). Camera-orbit-proof via a per-frame updater."""
    rig = _FxRig(mob, scene, depth, squeeze, zoom, invert=True)
    if hasattr(mob, "set_stroke"):
        mob.set_stroke(width=0)
    mob.paint = mob.paint.but(texture=rig.cam2)
    mob.set_material(m.Material(roughness=roughness, reflectance=reflectance))
    if tint is not None:
        mob.set_fill(tint)
    mob._fx_rig = rig                      # keep alive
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


def cinematic(camera, bloom=0.1, agx=True, exposure=1.0, ao=0.0):
    """One-liner post look: glow + filmic tone mapping on the scene camera."""
    camera.bloom = bloom
    if agx:
        camera.tone_mapping = "agx"
    camera.exposure = exposure
    if ao:
        camera.ambient_occlusion = ao
    return camera
