"""Step-2a: N boxes each moving INDEPENDENTLY (own speed+direction, traffic-like lanes,
wrap-around) while the CAMERA rotates too. All per-frame math = vectorized numpy."""
import os, time
import numpy as np
import manimgx as m

N = int(os.environ.get("N_BOXES", "2000"))
m.config.pixel_width, m.config.pixel_height, m.config.frame_rate = 854, 480, 24
rng = np.random.default_rng(7)

BV = np.array([[x,y,z] for z in (0,1) for y in (0,1) for x in (0,1)], float) - [0.5,0.0,0.5]
BT = np.array([[0,2,1],[1,2,3],[4,5,6],[5,7,6],[0,1,4],[1,5,4],
               [2,6,3],[3,6,7],[0,4,2],[2,4,6],[1,3,5],[3,7,5]])
EXT = 14.0  # half-size of the world; wrap at +/-EXT

class Traffic(m.ThreeDScene):
    def construct(self):
        self.set_camera_orientation(phi=60*m.DEGREES, theta=-45*m.DEGREES)
        # per-instance state tables
        pos = np.stack([rng.uniform(-EXT,EXT,N), np.zeros(N), rng.uniform(-EXT,EXT,N)],1)
        h   = rng.uniform(0.25,0.9,N)
        sizes = np.stack([np.full(N,0.4), h, np.full(N,0.4)],1)
        along_x = rng.random(N) < 0.5                       # half drive along x, half along z
        speed = rng.uniform(1.0,4.0,N) * rng.choice([-1,1],N)  # each its OWN speed & direction
        vel = np.zeros((N,3)); vel[along_x,0]=speed[along_x]; vel[~along_x,2]=speed[~along_x]
        cols = np.column_stack([rng.uniform(0.3,0.9,(N,3)), np.ones(N)])

        base = BV[None]*sizes[:,None]                        # (N,8,3) local, precomputed once
        mesh = m.MeshMobject((base+pos[:,None]).reshape(-1,3),
                             (BT[None]+(np.arange(N)*8)[:,None,None]).reshape(-1,3),
                             vertex_colors=np.repeat(cols,8,axis=0))
        self.add(mesh)

        state = {"pos": pos}
        def drive(mo, dt):
            p = state["pos"]
            p += vel*dt                                      # ALL N moves in one line
            p[:,0] = (p[:,0]+EXT) % (2*EXT) - EXT            # wrap-around, vectorized
            p[:,2] = (p[:,2]+EXT) % (2*EXT) - EXT
            mo.points = (base + p[:,None]).reshape(-1,3)     # one assignment
        mesh.add_updater(drive)
        self.begin_ambient_camera_rotation(rate=0.25)        # camera turns at the same time
        self.wait(2)

t0=time.time()
Traffic().render(f"/tmp/bench_indep_{N}.mp4")
w=time.time()-t0
print(f"INDEP N={N} WALL={round(w,1)}s ms/frame={round(w/48*1000)}")
