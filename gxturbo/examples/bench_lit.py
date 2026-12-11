"""Step-2b v2: independent-motion city WITH shading — z-up (GX convention)."""
import os, time
import numpy as np
import manimgx as m

N = int(os.environ.get("N_BOXES", "2000"))
m.config.pixel_width, m.config.pixel_height, m.config.frame_rate = 854, 480, 24
rng = np.random.default_rng(7)

# unit box, base on z=0, z up. FLAT shading needs per-face vertices (24, not 8):
# shared corners make the engine average normals -> boxes look like pebbles.
_C = np.array([[x,y,z] for z in (0,1) for y in (0,1) for x in (0,1)], float) - [0.5,0.5,0.0]
_FACES = [  # 4 corner-indices per face, CCW seen from outside
    [0,1,3,2],  # bottom  (z=0, seen from below -> order gives -z normal)
    [4,6,7,5],  # top
    [0,4,5,1],  # y=-     front
    [2,3,7,6],  # y=+     back
    [0,2,6,4],  # x=-     left
    [1,5,7,3],  # x=+     right
]
BV = np.array([_C[i] for f in _FACES for i in f])            # (24,3)
BT = np.array([[q, q+1, q+2, q, q+2, q+3] for q in range(0,24,4)]).reshape(-1,3)
EXT = 14.0

class LitTraffic(m.ThreeDScene):
    def construct(self):
        self.set_camera_orientation(phi=55*m.DEGREES, theta=-45*m.DEGREES, zoom=0.28)
        self.camera.ambient_occlusion = 1.0

        pos = np.stack([rng.uniform(-EXT,EXT,N), rng.uniform(-EXT,EXT,N), np.zeros(N)],1)
        h   = rng.uniform(0.25,0.9,N)
        sizes = np.stack([np.full(N,0.4), np.full(N,0.4), h],1)
        along_x = rng.random(N) < 0.5
        speed = rng.uniform(1.0,4.0,N) * rng.choice([-1,1],N)
        vel = np.zeros((N,3)); vel[along_x,0]=speed[along_x]; vel[~along_x,1]=speed[~along_x]
        cols = np.column_stack([rng.uniform(0.35,0.85,(N,3)), np.ones(N)])

        base = BV[None]*sizes[:,None]
        mesh = m.MeshMobject((base+pos[:,None]).reshape(-1,3),
                             (BT[None]+(np.arange(N)*24)[:,None,None]).reshape(-1,3),
                             vertex_colors=np.repeat(cols,24,axis=0))
        mesh.set_material(m.Material())

        G = EXT + 2
        ground = m.MeshMobject(np.array([[-G,-G,0],[G,-G,0],[-G,G,0],[G,G,0]],float),
                               np.array([[0,1,2],[1,3,2]]))
        ground.set_fill(m.GREY_C, opacity=1).set_material(m.Material())

        self.add(ground, mesh)
        self.add(m.SunLight(6*m.RIGHT+4*m.UP+8*m.OUT, intensity=1.2, shadows=True),
                 m.AmbientLight(intensity=0.25))

        state = {"pos": pos}
        def drive(mo, dt):
            p = state["pos"]; p += vel*dt
            p[:,0] = (p[:,0]+EXT) % (2*EXT) - EXT
            p[:,1] = (p[:,1]+EXT) % (2*EXT) - EXT
            mo.points = (base + p[:,None]).reshape(-1,3)
        mesh.add_updater(drive)
        self.begin_ambient_camera_rotation(rate=0.25)
        self.wait(2)

t0=time.time()
LitTraffic().render(f"/tmp/bench_lit_{N}.mp4")
w=time.time()-t0
print(f"LIT N={N} WALL={round(w,1)}s ms/frame={round(w/48*1000)}")
