"""gxturbo.fx — rasterizer-speed fakes of ray-traced effects (GX self-sufficiency).

The engine hides two cinematic superpowers:
  1. MeshMobject(texture=Camera) — a LIVE second camera view painted on a mesh,
     redrawn every frame. This is the game-engine tool behind mirrors, portals,
     screens and fake refraction.
  2. Camera post attrs: .bloom (glow), .tone_mapping="agx" (filmic), .exposure,
     .ambient_occlusion — set them on scene.camera in construct().

lens_ball(): fake-refraction glass sphere (lens ball). A texture Camera aims at
the scenery behind the ball; the sphere's UVs are a flipped screen-space map, so
the image appears INVERTED inside the ball — the real lens-ball cue. Costs ~one
extra view render per frame (measured: negligible at 480p).
v1 limitation: UVs assume the MAIN camera direction given at build time; a wildly
orbiting main camera needs an updater recomputing UVs (future work).
"""
import numpy as np
import manimgx as m


def lens_ball(center, radius, behind_point, main_theta=-90 * m.DEGREES,
              tex_phi=80 * m.DEGREES, tex_zoom=2.2, segs=(48, 25),
              squeeze=0.46):
    """Returns (ball_mobject, texture_camera). Add the ball to the scene.

    center/radius: the glass sphere. behind_point: what it should appear to
    refract (the texture camera's frame center). main_theta: the MAIN camera's
    theta when viewing (UV axes derive from it)."""
    C = np.asarray(center, float)
    cam2 = m.Camera(three_d=True, phi=tex_phi, theta=main_theta, zoom=tex_zoom)
    cam2.frame.move_to(np.asarray(behind_point, float))

    u_ = np.linspace(0, 2 * np.pi, segs[0], endpoint=False)
    v_ = np.linspace(0, np.pi, segs[1])
    uu, vv = np.meshgrid(u_, v_)
    verts = np.column_stack([(np.sin(vv) * np.cos(uu)).ravel(),
                             (np.sin(vv) * np.sin(uu)).ravel(),
                             np.cos(vv).ravel()]) * radius + C
    n_u, n_v = segs
    tris = []
    for i in range(n_v - 1):
        for j in range(n_u):
            a = i * n_u + j; b = i * n_u + (j + 1) % n_u
            c = (i + 1) * n_u + j; d = (i + 1) * n_u + (j + 1) % n_u
            tris += [[a, b, c], [b, d, c]]
    local = (verts - C) / radius
    # main camera right/up in world, from its theta (phi≈side view assumed)
    ct, st = np.cos(main_theta + np.pi / 2), np.sin(main_theta + np.pi / 2)
    right = np.array([ct, st, 0.0])
    uvs = np.column_stack([0.5 - (local @ right) * squeeze,
                           0.5 + local[:, 2] * squeeze])
    ball = m.MeshMobject(verts, np.array(tris), uvs=uvs, texture=cam2)
    ball.set_material(m.Material(roughness=0.05, reflectance=0.9))
    return ball, cam2


def cinematic(camera, bloom=0.1, agx=True, exposure=1.0, ao=0.0):
    """One-liner post look: scene.camera glow + filmic tone mapping."""
    camera.bloom = bloom
    if agx:
        camera.tone_mapping = "agx"
    camera.exposure = exposure
    if ao:
        camera.ambient_occlusion = ao
    return camera
