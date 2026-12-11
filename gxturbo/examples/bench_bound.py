"""Step-1 prototype v2: city as ONE MeshMobject (true 3D triangle mesh)."""
import os, time
import numpy as np
import manimgx as m

N = int(os.environ.get("N_BOXES", "2000"))
m.config.pixel_width, m.config.pixel_height, m.config.frame_rate = 854, 480, 24
rng = np.random.default_rng(7)

# unit box template: 8 verts, 12 tris (outward winding)
BV = np.array([[x,y,z] for z in (0,1) for y in (0,1) for x in (0,1)], float) - [0.5,0.0,0.5]
BT = np.array([
 [0,2,1],[1,2,3],  # z=0 face
 [4,5,6],[5,7,6],  # z=1
 [0,1,4],[1,5,4],  # y=0 bottom
 [2,6,3],[3,6,7],  # y=1 top
 [0,4,2],[2,4,6],  # x=0
 [1,3,5],[3,7,5],  # x=1
])

def build_city_mesh(N):
    side = int(np.ceil(np.sqrt(N)))
    i = np.arange(N)
    x = (i % side) - side/2; z = (i // side) - side/2
    h = rng.uniform(0.2, 1.2, N)
    scale = np.stack([np.full(N,0.45), h, np.full(N,0.45)],1)      # (N,3)
    off   = np.stack([x*0.6, np.zeros(N), z*0.6],1)                # (N,3)
    verts = (BV[None]*scale[:,None]+off[:,None]).reshape(-1,3)     # (N*8,3)
    tris  = (BT[None] + (np.arange(N)*8)[:,None,None]).reshape(-1,3)
    # per-building color: windowsy blues/greys
    cols = np.stack([rng.uniform(0.25,0.5,N), rng.uniform(0.35,0.6,N), rng.uniform(0.5,0.8,N), np.ones(N)],1)
    vcols = np.repeat(cols, 8, axis=0)  # (N*8, 4) RGBA
    return m.MeshMobject(verts, tris, vertex_colors=vcols)

class City(m.ThreeDScene):
    def construct(self):
        self.set_camera_orientation(phi=65*m.DEGREES, theta=-45*m.DEGREES)
        t=time.time()
        city = build_city_mesh(N)
        print(f"  build={round(time.time()-t,2)}s verts={city.points.shape}", flush=True)
        self.add(city)
        city.add_updater(lambda mo, dt: mo.rotate(0.2*dt, axis=m.UP))
        self.wait(2)

t0=time.time()
City().render(f"/tmp/bench_mesh_{N}.mp4")
w=time.time()-t0
print(f"MESH N={N} WALL={round(w,1)}s ms/frame={round(w/48*1000)}")
