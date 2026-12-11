import os, time
import numpy as np
import manimgx as m

N = int(os.environ.get("N_BOXES", "500"))
MODE = os.environ.get("MODE", "move")  # move = every box animates; cam = only camera moves
m.config.pixel_width, m.config.pixel_height, m.config.frame_rate = 854, 480, 24
rng = np.random.default_rng(7)

class City(m.ThreeDScene):
    def construct(self):
        self.set_camera_orientation(phi=65*m.DEGREES, theta=-45*m.DEGREES)
        side = int(np.ceil(np.sqrt(N)))
        boxes = m.Group()
        for i in range(N):
            x, z = (i % side) - side/2, (i // side) - side/2
            h = float(rng.uniform(0.2, 1.2))
            b = m.Cube(side_length=0.45)
            b.stretch(h/0.45, 1).move_to([x*0.6, h/2, z*0.6])
            b.set_fill(m.BLUE_E, opacity=1).set_stroke(width=0)
            boxes.add(b)
        self.add(boxes)
        if MODE == "move":
            boxes.add_updater(lambda g, dt: g.rotate(0.2*dt, axis=m.UP))
        else:
            self.begin_ambient_camera_rotation(rate=0.2)
        self.wait(2)

t0 = time.time()
City().render(f"/tmp/bench_{MODE}_{N}.mp4")
w = time.time()-t0
print(f"MODE={MODE} N={N} WALL={round(w,1)}s ms/frame={round(w/48*1000)}")
