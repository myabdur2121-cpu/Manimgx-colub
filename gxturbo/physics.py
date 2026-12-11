"""gxturbo.physics — vectorized physics for bound crowds (BoxWorld / ModelCrowd).

Physics here is just per-frame table math on (N,3) arrays — no per-object Python:

    world = BoxWorld(sizes, positions, colors)
    phys  = Physics(world, gravity=9.8, bounce=0.6)
    self.add(phys.attach().mobject)            # rain / fountains / crashes

Features (v1, living-tool: extend when a real video needs more):
  gravity        pull on z            vel[:,2] -= g*dt
  floor bounce   restitution < 1      vel[:,2] = -vel[:,2]*bounce at z=floor
  friction       horizontal damp on ground contact
  drag           air damp             vel *= 1-drag*dt
  walls          reflect at |x|,|y| > walls
Works on any object with .pos (N,3), .vel (N,3), .mobject and ._verts().
"""
import numpy as np


class Physics:
    def __init__(self, world, gravity=9.8, floor=0.0, bounce=0.55,
                 friction=0.1, drag=0.0, walls=None):
        self.w = world
        self.gravity, self.floor, self.bounce = gravity, floor, bounce
        self.friction, self.drag, self.walls = friction, drag, walls

    def step(self, dt):
        w = self.w
        w.vel[:, 2] -= self.gravity * dt
        if self.drag:
            w.vel *= max(0.0, 1.0 - self.drag * dt)
        w.pos += w.vel * dt
        below = w.pos[:, 2] < self.floor                 # floor contact
        if below.any():
            w.pos[below, 2] = self.floor
            w.vel[below, 2] = -w.vel[below, 2] * self.bounce
            w.vel[below, :2] *= max(0.0, 1.0 - self.friction)
            tiny = below & (np.abs(w.vel[:, 2]) < 0.15)  # settle, stop jitter
            w.vel[tiny, 2] = 0.0
        if self.walls is not None:
            e = float(self.walls)
            for ax in (0, 1):
                out = np.abs(w.pos[:, ax]) > e
                if out.any():
                    w.pos[out, ax] = np.sign(w.pos[out, ax]) * e
                    w.vel[out, ax] *= -self.bounce

    def attach(self):
        def drive(mo, dt):
            if dt > 0:
                self.step(dt)
            mo.points = self.w._verts()
        self.w.mobject.add_updater(drive)
        return self.w
