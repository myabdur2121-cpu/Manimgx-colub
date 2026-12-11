"""gxturbo.physics v2 — a real (still vectorized) physics toolbox for bound crowds.

Layers:
  FORCES   composable accelerations: Gravity, Wind, Vortex, Attractor, Turbulence
  CONTACT  floor/walls restitution + friction (v1), object-object collisions
           (sphere model, cKDTree broadphase) when radius= is given
  SPIN     per-instance angular velocity (tumbling debris) via vectorized Rodrigues
  BRAINS   Flock — boids steering (separation/alignment/cohesion) as a force

All of it is per-frame (N,3) table math. Works on BoxWorld / ModelCrowd
(.pos/.vel/._verts()/.mobject; stamps at ._base or ._stamp for spin).

    phys = Physics(world, forces=[Gravity(), Wind((2,0,0), gust=.5)],
                   radius=0.2, bounce=.5, spin=True)
    self.add(phys.attach().mobject)
"""
import numpy as np
try:
    from scipy.spatial import cKDTree
except ImportError:          # collisions/flock then unavailable
    cKDTree = None


# ---------------- forces ----------------
class Gravity:
    def __init__(self, g=9.8, direction=(0, 0, -1)):
        self.a = np.asarray(direction, float) * g
    def __call__(self, pos, vel, t):
        return self.a

class Wind:
    """Steady push + optional sinusoidal gusting."""
    def __init__(self, vector, gust=0.0, freq=1.0):
        self.v = np.asarray(vector, float); self.gust, self.freq = gust, freq
    def __call__(self, pos, vel, t):
        return self.v * (1.0 + self.gust * np.sin(t * self.freq * 2 * np.pi))

class Vortex:
    """Tornado as a WIND FIELD: velocities steer toward a target spiral flow.
    (Pure force-push version flings bodies outward — centrifugal runaway.)"""
    def __init__(self, center=(0, 0), swirl=10.0, pull=3.0, lift=5.0,
                 core=2.0, gain=3.0, ceiling=10.0):
        self.c = np.asarray(center, float)
        self.swirl, self.pull, self.lift = swirl, pull, lift
        self.core, self.gain, self.ceiling = core, gain, ceiling
    def __call__(self, pos, vel, t):
        d = pos[:, :2] - self.c
        r = np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
        u = d / r
        tang = np.column_stack([-u[:, 1], u[:, 0]])
        fall = self.core / (self.core + r)
        vt = np.zeros_like(pos)                       # target flow
        vt[:, :2] = tang * self.swirl * fall - u * self.pull
        vt[:, 2] = self.lift * fall[:, 0] * np.clip(1 - pos[:, 2] / self.ceiling, 0, 1)
        return (vt - vel) * self.gain

class Attractor:
    """Point gravity (planets, magnets): a = mu * (p-x)/|p-x|^3, softened."""
    def __init__(self, point, mu=30.0, soft=0.5):
        self.p = np.asarray(point, float); self.mu, self.soft = mu, soft
    def __call__(self, pos, vel, t):
        d = self.p - pos
        r2 = (d * d).sum(1, keepdims=True) + self.soft ** 2
        return self.mu * d / r2 ** 1.5

class Turbulence:
    """Cheap smooth noise — per-axis sines with per-instance phase."""
    def __init__(self, strength=3.0, freq=0.7, seed=0):
        self.s, self.f, self.seed = strength, freq, seed
        self._phase = None
    def __call__(self, pos, vel, t):
        if self._phase is None or len(self._phase) != len(pos):
            self._phase = np.random.default_rng(self.seed).uniform(0, 6.283, (len(pos), 3))
        return self.s * np.sin(2 * np.pi * self.f * t + self._phase + pos * 0.35)

class Flock:
    """Boids steering as a force: separation + alignment + cohesion + homing."""
    def __init__(self, radius=1.5, separation=8.0, alignment=2.0, cohesion=1.5,
                 home=(0, 0, 6), homing=0.6, vmin=2.0, vmax=6.0):
        self.r, self.ws, self.wa, self.wc = radius, separation, alignment, cohesion
        self.home, self.wh = np.asarray(home, float), homing
        self.vmin, self.vmax = vmin, vmax
    def __call__(self, pos, vel, t):
        n = len(pos)
        acc = (self.home - pos) * self.wh
        if cKDTree is not None:
            pairs = cKDTree(pos).query_pairs(self.r, output_type="ndarray")
            if len(pairs):
                i, j = pairs[:, 0], pairs[:, 1]
                d = pos[j] - pos[i]
                dist = np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
                push = d / dist / dist                   # 1/r separation
                np.add.at(acc, i, -self.ws * push)
                np.add.at(acc, j, +self.ws * push)
                dv = vel[j] - vel[i]
                np.add.at(acc, i, +self.wa * dv); np.add.at(acc, j, -self.wa * dv)
                np.add.at(acc, i, +self.wc * d);  np.add.at(acc, j, -self.wc * d)
        return acc
    def clamp(self, vel):
        sp = np.linalg.norm(vel, axis=1, keepdims=True) + 1e-9
        return vel / sp * np.clip(sp, self.vmin, self.vmax)


# ---------------- the stepper ----------------
class Physics:
    def __init__(self, world, forces=None, floor=0.0, bounce=0.55, friction=0.1,
                 walls=None, radius=None, restitution=0.4, spin=False, seed=0):
        self.w, self.t = world, 0.0
        self.forces = list(forces) if forces is not None else [Gravity()]
        self.floor, self.bounce, self.friction, self.walls = floor, bounce, friction, walls
        self.radius, self.restitution = radius, restitution
        self._stamps = getattr(world, "_stamp", None)
        if self._stamps is None:
            self._stamps = getattr(world, "_base", None)
        self.omega = None
        if spin:
            rng = np.random.default_rng(seed)
            self.omega = rng.uniform(-3, 3, (len(world.pos), 3))

    def step(self, dt):
        w, t = self.w, self.t
        acc = np.zeros_like(w.pos)
        flock = None
        for f in self.forces:
            acc = acc + f(w.pos, w.vel, t)
            if isinstance(f, Flock):
                flock = f
        w.vel += acc * dt
        if flock is not None:
            w.vel = flock.clamp(w.vel)
        w.pos += w.vel * dt

        if self.radius is not None and cKDTree is not None:     # collisions
            r2 = 2 * self.radius
            pairs = cKDTree(w.pos).query_pairs(r2, output_type="ndarray")
            if len(pairs):
                i, j = pairs[:, 0], pairs[:, 1]
                d = w.pos[j] - w.pos[i]
                dist = np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
                nrm = d / dist
                overlap = (r2 - dist) * 0.5
                np.add.at(w.pos, i, -nrm * overlap); np.add.at(w.pos, j, +nrm * overlap)
                vn = ((w.vel[j] - w.vel[i]) * nrm).sum(1, keepdims=True)
                hit = vn[:, 0] < 0
                imp = -(1 + self.restitution) * vn[hit] * 0.5 * nrm[hit]
                np.add.at(w.vel, i[hit], -imp); np.add.at(w.vel, j[hit], +imp)

        below = w.pos[:, 2] < self.floor                         # floor
        if below.any():
            w.pos[below, 2] = self.floor
            w.vel[below, 2] = -w.vel[below, 2] * self.bounce
            w.vel[below, :2] *= max(0.0, 1.0 - self.friction)
            tiny = below & (np.abs(w.vel[:, 2]) < 0.15)
            w.vel[tiny, 2] = 0.0
        if self.walls is not None:
            e = float(self.walls)
            for ax in (0, 1):
                out = np.abs(w.pos[:, ax]) > e
                if out.any():
                    w.pos[out, ax] = np.sign(w.pos[out, ax]) * e
                    w.vel[out, ax] *= -self.bounce

        if self.omega is not None and self._stamps is not None:  # tumbling
            ang = np.linalg.norm(self.omega, axis=1, keepdims=True) * dt + 1e-12
            ax = self.omega / ang * dt
            ax /= np.linalg.norm(ax, axis=1, keepdims=True) + 1e-12
            c, s = np.cos(ang)[:, None], np.sin(ang)[:, None]
            V = self._stamps
            av = np.cross(np.broadcast_to(ax[:, None], V.shape), V)
            ad = (V * ax[:, None]).sum(2, keepdims=True)
            V[:] = V * c + av * s + ax[:, None] * ad * (1 - c[:, 0, None])
        self.t += dt

    def attach(self):
        def drive(mo, dt):
            if dt > 0:
                self.step(dt)
            mo.points = self.w._verts()
        self.w.mobject.add_updater(drive)
        return self.w


# ================= universal engine =================
class PhysicsWorld:
    """ONE physics world for EVERY kind of object in a scene.

        world = PhysicsWorld(forces=[Gravity()], floor=0, walls=9)
        world.add(duck, velocity=(2,0,7))        # ANY mobject (hero, imported...)
        world.add(cube, spin=(0,2,3))
        world.add_crowd(boxes)                   # BoxWorld / ModelCrowd (thousands)
        world.attach()                           # one updater drives it all

    Heroes and crowds share the same force list, the same floor/walls and ONE
    collision broadphase (per-body radius & mass, impulse response) — so a hero
    duck bounces off crowd cubes and other heroes alike. Bodies are spheres for
    contact purposes (radius auto-estimated from the bounding box; override).
    """
    def __init__(self, forces=None, floor=0.0, bounce=0.55, friction=0.1,
                 walls=None, collisions=True, restitution=0.4):
        self.forces = list(forces) if forces is not None else [Gravity()]
        self.floor, self.bounce, self.friction = floor, bounce, friction
        self.walls, self.collisions, self.restitution = walls, collisions, restitution
        self.heroes = []      # dicts: mob, vel, radius, mass, lift, spin
        self.crowds = []      # dicts: crowd, radius, mass
        self.t = 0.0
        self._anchor = None

    # ---------- registration ----------
    def add(self, mob, velocity=(0, 0, 0), radius=None, mass=None,
            spin=None, bounce=None):
        if hasattr(mob, "get_all_points"):
            pts = np.asarray(mob.get_all_points())
        else:
            pts = np.asarray(mob.points)
        if len(pts) == 0:        # grouped mobjects keep points in children
            pts = np.vstack([np.asarray(sm.points) for sm in mob.get_family()
                             if len(getattr(sm, "points", ())) > 0])
        lo, hi = pts.min(0), pts.max(0)
        ext = hi - lo
        c = (hi + lo) / 2
        self.heroes.append(dict(
            mob=mob, vel=np.array(velocity, float),
            radius=float(radius) if radius is not None else float(ext.max()) * 0.5,
            mass=float(mass) if mass is not None else float(ext.prod()) + 0.1,
            lift=float(c[2] - lo[2]),               # center sits this high
            spin=np.array(spin, float) if spin is not None else None,
            bounce=self.bounce if bounce is None else bounce))
        if self._anchor is None:
            self._anchor = mob
        return self

    def add_crowd(self, crowd, radius=None, mass=None):
        if radius is None:
            sizes = getattr(crowd, "sizes", None)
            radius = float(np.mean(sizes)) * 0.5 if sizes is not None else 0.2
        self.crowds.append(dict(crowd=crowd, radius=radius,
                                mass=mass if mass is not None else radius ** 3 * 8))
        if self._anchor is None:
            self._anchor = crowd.mobject
        return self

    # ---------- one global step ----------
    def _gather(self):
        P = [np.array([h["mob"].get_center() for h in self.heroes])] if self.heroes \
            else [np.zeros((0, 3))]
        V = [np.array([h["vel"] for h in self.heroes])] if self.heroes \
            else [np.zeros((0, 3))]
        R = [np.array([h["radius"] for h in self.heroes])]
        M = [np.array([h["mass"] for h in self.heroes])]
        L = [np.array([h["lift"] for h in self.heroes])]
        for c in self.crowds:
            k = len(c["crowd"].pos)
            P.append(c["crowd"].pos); V.append(c["crowd"].vel)
            R.append(np.full(k, c["radius"])); M.append(np.full(k, c["mass"]))
            L.append(np.zeros(k))           # crowd pos is base-on-ground already
        return (np.vstack(P), np.vstack(V), np.concatenate(R),
                np.concatenate(M), np.concatenate(L))

    def step(self, dt):
        P, V, R, M, L = self._gather()
        if not len(P):
            return
        acc = np.zeros_like(P)
        flock = None
        for f in self.forces:
            acc = acc + f(P, V, self.t)
            if isinstance(f, Flock):
                flock = f
        V = V + acc * dt
        if flock is not None:
            V = flock.clamp(V)
        P = P + V * dt

        if self.collisions and cKDTree is not None and len(P) > 1:
            pairs = cKDTree(P).query_pairs(2 * R.max(), output_type="ndarray")
            if len(pairs):
                i, j = pairs[:, 0], pairs[:, 1]
                d = P[j] - P[i]
                dist = np.linalg.norm(d, axis=1) + 1e-9
                tgt = R[i] + R[j]
                hit = dist < tgt
                i, j, d, dist, tgt = i[hit], j[hit], d[hit], dist[hit], tgt[hit]
                if len(i):
                    nrm = d / dist[:, None]
                    wi = M[j] / (M[i] + M[j]); wj = M[i] / (M[i] + M[j])
                    push = (tgt - dist)[:, None] * nrm
                    np.add.at(P, i, -push * wi[:, None])
                    np.add.at(P, j, +push * wj[:, None])
                    vn = ((V[j] - V[i]) * nrm).sum(1)
                    ap = vn < 0
                    imp = (-(1 + self.restitution) * vn[ap])[:, None] * nrm[ap]
                    np.add.at(V, i[ap], -imp * wi[ap][:, None])
                    np.add.at(V, j[ap], +imp * wj[ap][:, None])

        ground = self.floor + L                      # per-body contact height
        below = P[:, 2] < ground
        if below.any():
            P[below, 2] = ground[below]
            V[below, 2] = -V[below, 2] * self.bounce
            V[below, :2] *= max(0.0, 1.0 - self.friction)
            tiny = below & (np.abs(V[:, 2]) < 0.15)
            V[tiny, 2] = 0.0
        if self.walls is not None:
            e = float(self.walls)
            for ax in (0, 1):
                out = np.abs(P[:, ax]) > e
                if out.any():
                    P[out, ax] = np.sign(P[out, ax]) * e
                    V[out, ax] *= -self.bounce

        # ---------- scatter back ----------
        nh = len(self.heroes)
        for idx, h in enumerate(self.heroes):
            delta = P[idx] - h["mob"].get_center()
            if np.abs(delta).max() > 1e-9:
                h["mob"].shift(delta)
            h["vel"][:] = V[idx]
            if h["spin"] is not None:
                w = np.linalg.norm(h["spin"])
                if w > 1e-9:
                    h["mob"].rotate(w * dt, axis=h["spin"] / w)
        ofs = nh
        for c in self.crowds:
            k = len(c["crowd"].pos)
            c["crowd"].pos[:] = P[ofs:ofs + k]
            c["crowd"].vel[:] = V[ofs:ofs + k]
            c["crowd"].mobject.points = c["crowd"]._verts()
            ofs += k
        self.t += dt

    def attach(self):
        def drive(mo, dt):
            if dt > 0:
                self.step(dt)
        self._anchor.add_updater(drive)
        return self
