"""Outrun the Lava - creatures that start out unable to stand teach themselves to walk, then run.

Nobody programs the walk. Every creature has bones, joint muscles and a small random neural
network. The ones that get furthest have children with slightly changed bodies and brains.

Run:       python3 driving_ai.py      (needs: pip3 install pygame numpy)
Controls:  UP / DOWN = simulation speed   SPACE = pause   R = start again   ESC = quit
           P = race the champions of past generations     G = moon gravity
           DRAG a creature with the mouse to pick it up and throw it
"""
import colorsys
import math
import random
import time
import numpy as np
import pygame
from pygame import gfxdraw

W, H, PANEL = 1400, 800, 400
VW = W - PANEL                              # width of the world view
PPM = 78                                    # pixels per metre
SPEEDS = [1, 2, 4, 0]                       # 0 = as fast as the computer can

INK, DIM, CARD, BACK = (240, 234, 226), (150, 140, 138), (34, 28, 34), (22, 18, 24)
GOLD, GREEN, RED, BLUE = (255, 190, 84), (112, 214, 150), (244, 92, 74), (120, 170, 236)

# ---------------------------------------------------------------- body plan
HIP, MID, SHO, HEAD, TAIL1, TAIL2 = range(6)
# legs: far hind, far front, near hind, near front -> (root, knee, foot)
LEGS = [(HIP, 6, 7), (SHO, 8, 9), (HIP, 10, 11), (SHO, 12, 13)]
FEET = [leg[2] for leg in LEGS]
N_NODES = 14
MASS = np.array([3, 2, 3, 0.7, 0.35, 0.15] + [0.5, 0.4] * 4)
RADIUS = np.array([0.17, 0.12, 0.16, 0.11, 0.03, 0.02] + [0.05, 0.05] * 4)
BONES = [(HIP, MID), (MID, SHO), (HIP, SHO), (SHO, HEAD), (MID, HEAD), (HIP, TAIL1), (MID, TAIL1),
         (TAIL1, TAIL2), (HIP, TAIL2)] + [b for r, k, f in LEGS for b in ((r, k), (k, f))]
A, B = np.array(BONES).T
STIFF = np.array([8000, 8000, 8000, 3000, 3000, 1200, 1200, 500, 300] + [8000] * 8, float)
DAMP = np.array([40, 40, 40, 16, 16, 7, 7, 3, 3] + [28] * 8, float)
# joints: hip then knee of every leg -> pivot, child, and the bone they are measured against
JOINTS = [j for r, k, f in LEGS for j in ((r, k, HIP, SHO), (k, f, r, k))]
PIVOT, CHILD, FROM, TO = np.array(JOINTS).T
REST = np.array([-math.pi / 2 + 0.35, -0.75, -math.pi / 2 - 0.35, 0.75] * 2)
SWING = np.array([0.8, -0.65, 0.8, 0.65] * 2)


def incidence(plus, minus):
    m = np.zeros((N_NODES, len(plus)))
    m[plus, np.arange(len(plus))] += 1
    m[minus, np.arange(len(plus))] -= 1
    return m


BONE_M, CHILD_M, FRAME_M = incidence(A, B), incidence(CHILD, PIVOT), incidence(FROM, TO)
SUB, DT = 8, 1 / 480
KP, KD, MAX_TORQUE, FRICTION = 75.0, 3.2, 75.0, 1.1

# genes: ten for the body, the rest are brain connections
N_BODY, N_IN, N_HID, N_OUT = 10, 11, 10, 8
N_GENES = N_BODY + (N_IN + 1) * N_HID + (N_HID + 1) * N_OUT
N_POP, ELITES, MAX_TICKS = 40, 4, 60 * 75


# ---------------------------------------------------------------- land
LAND_X0, LAND_STEP = -40.0, 0.05


def make_land():
    """Flat at first, then rolling, then properly rough."""
    x = np.arange(LAND_X0, 420, LAND_STEP)
    y = np.zeros_like(x)
    for wave, size, start in ((13, 0.42, 8), (5.3, 0.17, 14), (2.1, 0.07, 26), (1.1, 0.035, 45)):
        grow = np.clip((x - start) / 40, 0, 1)
        y += np.sin(x * 2 * np.pi / wave + random.uniform(0, 6.28)) * size * grow
    y += 0.02 * np.sin(x * 2.7)
    return y, np.gradient(y, LAND_STEP)


LAND, SLOPE = make_land()


def land_at(x):
    i = np.clip(((np.asarray(x) - LAND_X0) / LAND_STEP).astype(int), 0, len(LAND) - 1)
    return LAND[i], SLOPE[i]


def height(x):
    return float(LAND[min(len(LAND) - 1, max(0, int((x - LAND_X0) / LAND_STEP)))])


# ---------------------------------------------------------------- learning
class Herd:
    def __init__(self, genes=None, founder=None, labels=None):
        n = N_POP if genes is None else len(genes)
        self.genes = np.random.normal(0, 0.55, (n, N_GENES)) if genes is None else np.array(genes)
        if genes is None:
            self.genes[:, :N_BODY] *= 1.2
        self.founder = np.arange(n) if founder is None else np.array(founder)
        self.labels, self.gen, self.gravity = labels, 1, 9.8
        self.history, self.families, self.album = [], [], {}
        self.record, self.news = 0.0, []
        self.reset()

    def reset(self):
        n, g = len(self.genes), np.tanh(self.genes[:, :N_BODY])
        size = lambda k, base, spread: base * (1 + spread * g[:, k])
        torso, neck, tail = size(0, 0.95, 0.3), size(5, 0.62, 0.45), size(6, 0.7, 0.45)
        ht, hs, ft, fs = size(1, 0.46, 0.35), size(2, 0.48, 0.35), size(3, 0.42, 0.35), size(4, 0.42, 0.35)
        self.bulk, self.spikes, self.freq = size(7, 1.0, 0.28), np.clip(g[:, 8], 0, 1), 1.35 * 2 ** (0.7 * g[:, 9])
        p = np.zeros((n, N_NODES, 2))
        rise = lambda th, sh: th * math.cos(0.35) + sh * math.cos(0.4)
        hip_y, sho_y = rise(ht, hs) + 0.06, rise(ft, fs) + 0.06
        dy = np.clip(sho_y - hip_y, -0.6 * torso, 0.6 * torso)
        dx = np.sqrt(torso ** 2 - dy ** 2)
        p[:, HIP, 1] = np.maximum(hip_y, sho_y - dy)
        p[:, SHO] = p[:, HIP] + np.c_[dx, dy]
        p[:, MID] = (p[:, HIP] + p[:, SHO]) / 2 + np.c_[0 * dx, 0.17 + 0 * dx]
        p[:, HEAD] = p[:, SHO] + np.c_[neck * 0.72, neck * 0.7]
        p[:, TAIL1] = p[:, HIP] + np.c_[-tail * 0.55, tail * 0.1]
        p[:, TAIL2] = p[:, TAIL1] + np.c_[-tail * 0.65, tail * 0.05]
        for i, (r, k, f) in enumerate(LEGS):
            th, sh, s = (ht, hs, 1) if r == HIP else (ft, fs, -1)
            p[:, k] = p[:, r] + np.c_[s * th * math.sin(0.35), -th * math.cos(0.35)]
            p[:, f] = p[:, k] + np.c_[-s * sh * math.sin(0.4), -sh * math.cos(0.4)]
        self.p, self.v = p, np.zeros_like(p)
        self.p[..., 1] += height(0) + 0.02
        self.rest = np.linalg.norm(p[:, B] - p[:, A], axis=2)
        w = self.genes[:, N_BODY:]
        k = (N_IN + 1) * N_HID
        self.w1, self.w2 = w[:, :k].reshape(n, N_HID, N_IN + 1), w[:, k:].reshape(n, N_OUT, N_HID + 1)
        self.inp, self.hid, self.out = np.zeros((n, N_IN)), np.zeros((n, N_HID)), np.zeros((n, N_OUT))
        self.alive, self.burnt = np.ones(n, bool), np.zeros(n, bool)
        self.dist, self.fitness = np.zeros(n), np.zeros(n)
        self.touch = np.zeros((n, 4), bool)
        self.steps_seen, self.ticks, self.lava = [], 0, -7.0
        self.falls, self.grab, self.thrown = [], None, np.zeros(n, bool)

    def lava_speed(self):
        return 0 if self.ticks < 120 else 0.35 + 0.05 * (self.ticks - 120) / 60

    def step(self):
        """One sixtieth of a second. Returns False once every creature is down."""
        if not self.alive.any() or self.ticks >= MAX_TICKS:
            return False
        self.ticks += 1
        self.lava += self.lava_speed() / 60
        p, v = self.p, self.v
        # sense and think
        body, spin = p[:, SHO] - p[:, HIP], v[:, SHO] - v[:, HIP]
        clock = self.ticks / 60 * self.freq * 2 * math.pi
        ground = land_at(p[:, HIP, 0])[0]
        self.inp = np.c_[np.sin(clock), np.cos(clock), np.arctan2(body[:, 1], body[:, 0]) * 2,
                         (body[:, 0] * spin[:, 1] - body[:, 1] * spin[:, 0]) * 0.3,
                         (p[:, HIP, 1] - ground - 0.8) * 2, v[:, HIP, 0] * 0.4, v[:, HIP, 1] * 0.4, self.touch * 1.0]
        one = np.ones((len(p), 1))
        self.hid = np.tanh(np.matmul(self.w1, np.c_[self.inp, one][..., None])[..., 0])
        self.out = np.tanh(np.matmul(self.w2, np.c_[self.hid, one][..., None])[..., 0])
        goal = REST + SWING * self.out
        power = np.where(self.alive, 1.0, 0.0)[:, None]
        weight = np.zeros((N_NODES, 2))
        weight[:, 1] = -MASS * self.gravity
        hit = np.zeros((len(p), N_NODES), bool)
        for _ in range(SUB):
            # bones: stiff springs
            d = p[:, B] - p[:, A]
            length = np.sqrt((d * d).sum(2)) + 1e-9
            d /= length[..., None]
            pull = STIFF * (length - self.rest) + DAMP * ((v[:, B] - v[:, A]) * d).sum(2)
            force = BONE_M @ (pull[..., None] * d) + weight
            # muscles: turn every joint towards the angle the brain asked for
            c, q = p[:, CHILD] - p[:, PIVOT], p[:, TO] - p[:, FROM]
            cv, qv = v[:, CHILD] - v[:, PIVOT], v[:, TO] - v[:, FROM]
            c2, q2 = (c * c).sum(2) + 1e-6, (q * q).sum(2) + 1e-6
            angle = np.arctan2(q[..., 0] * c[..., 1] - q[..., 1] * c[..., 0], (q * c).sum(2))
            rate = (c[..., 0] * cv[..., 1] - c[..., 1] * cv[..., 0]) / c2 - (q[..., 0] * qv[..., 1] - q[..., 1] * qv[..., 0]) / q2
            err = (goal - angle + math.pi) % (2 * math.pi) - math.pi
            torque = np.clip(KP * err * power - KD * rate * (0.25 + 0.75 * power), -MAX_TORQUE, MAX_TORQUE)
            fc, fq = (torque / c2)[..., None], (torque / q2)[..., None]
            force += CHILD_M @ (fc * np.stack((-c[..., 1], c[..., 0]), -1))
            force += FRAME_M @ (fq * np.stack((-q[..., 1], q[..., 0]), -1))
            # ground: push up, and grip
            ground, slope = land_at(p[..., 0])
            ny = 1 / np.sqrt(1 + slope * slope)
            nx = -slope * ny
            deep = (ground - p[..., 1]) * ny + RADIUS
            on = deep > 0
            hit |= on
            vn, vt = v[..., 0] * nx + v[..., 1] * ny, v[..., 0] * ny - v[..., 1] * nx
            up = np.where(on, np.clip(9000 * deep - 70 * vn, 0, 900), 0)
            grip = -np.clip(90 * vt, -FRICTION * up, FRICTION * up)
            force[..., 0] += up * nx + grip * ny
            force[..., 1] += up * ny - grip * nx
            if self.grab:
                i, node, gx, gy = self.grab
                force[i, node] += np.clip((np.array((gx, gy)) - p[i, node]) * 420 - v[i, node] * 22, -700, 700)
            v += force / MASS[:, None] * DT
            np.clip(v, -25, 25, out=v)
            v *= 0.9996
            p += v * DT
        self.touch = hit[:, FEET]
        self.steps_seen.append(self.touch.copy())
        x = (p[:, HIP, 0] + p[:, SHO, 0]) / 2
        if self.grab:
            self.thrown[self.grab[0]] = True
        self.dist = np.where(self.alive & ~self.thrown, np.maximum(self.dist, x - 0.45), self.dist)
        self.fitness = np.where(self.alive, self.dist + 0.1 * min(self.ticks / 60, 8), self.fitness)
        # belly or head on the ground, or caught by the lava, and it is over
        down = hit[:, [HIP, MID, SHO, HEAD]].any(1)
        if self.grab:
            down[self.grab[0]] = False
        burnt = p[:, HIP, 0] < self.lava
        for i in np.flatnonzero(self.alive & (down | burnt)):
            self.falls.append((x[i], p[i, HIP, 1], bool(burnt[i])))
        self.burnt |= p[:, SHO, 0] < self.lava - 0.3
        self.alive &= ~(down | burnt)
        return True

    def leader(self):
        far = np.where(self.alive, self.p[:, HIP, 0], -1e9)
        return int(far.argmax()) if self.alive.any() else int(self.dist.argmax())

    def evolve(self):
        order = self.fitness.argsort()[::-1]
        best = float(self.dist[order[0]])
        self.history.append((best, float(np.median(self.dist))))
        self.families.append(np.sort(self.founder))
        if best > self.record + 1:
            if self.gen > 1:
                self.news.append(("NEW RECORD", f"{best:.1f} metres in generation {self.gen}"))
            self.record = best
        self.album[self.gen] = (self.genes[order[0]].copy(), int(self.founder[order[0]]), best)
        recent = [h[0] for h in self.history[-7:]]
        stuck = len(recent) == 7 and max(recent[-4:]) < max(recent[:3]) * 1.04
        pool = order[:12]
        weight = np.linspace(1, 0.15, len(pool))
        weight /= weight.sum()
        genes, founder = [self.genes[i].copy() for i in order[:ELITES]], [self.founder[i] for i in order[:ELITES]]
        while len(genes) < len(self.genes):
            mum, dad = np.random.choice(pool, 2, p=weight)
            child = self.genes[mum].copy()
            if random.random() < 0.3:
                mix = np.random.random(N_GENES) < 0.4
                child[mix] = self.genes[dad][mix]
            change = np.random.random(N_GENES) < random.choice((0.05, 0.12, 0.3))
            size = random.choice((0.12, 0.3, 0.6)) * (1.6 if stuck else 1)
            step = np.random.normal(0, size, N_GENES)
            step[:N_BODY] *= 0.5
            child[change] += step[change]
            genes.append(child)
            founder.append(self.founder[mum])
        self.genes, self.founder = np.array(genes), np.array(founder)
        self.gen += 1
        self.reset()


# ---------------------------------------------------------------- creatures
def family_color(k, light=1.0):
    r, g, b = colorsys.hsv_to_rgb((k * 0.381966) % 1, 0.26 + 0.24 * ((k * 7) % 5) / 5, 0.58 + 0.24 * ((k * 3) % 4) / 4)
    return tuple(min(255, int(c * 255 * light)) for c in (r, g, b))


def shade(col, k):
    return tuple(max(0, min(255, int(c * k))) for c in col)


SMOOTH = [True]                             # soft edges; switched off for the crowd to save time


def blob(dst, pts, col):
    if not SMOOTH[0]:
        pygame.draw.polygon(dst, col, pts)
        return
    pts = [(int(x), int(y)) for x, y in pts]
    gfxdraw.filled_polygon(dst, pts, col)
    gfxdraw.aapolygon(dst, pts, col)


def disc(dst, x, y, r, col):
    if not SMOOTH[0]:
        pygame.draw.circle(dst, col, (x, y), r)
        return
    gfxdraw.filled_circle(dst, int(x), int(y), max(1, int(r)), col)
    gfxdraw.aacircle(dst, int(x), int(y), max(1, int(r)), col)


def limb(dst, a, b, ra, rb, col):
    dx, dy = b[0] - a[0], b[1] - a[1]
    d = math.hypot(dx, dy) or 1
    nx, ny = -dy / d, dx / d
    blob(dst, [(a[0] + nx * ra, a[1] + ny * ra), (b[0] + nx * rb, b[1] + ny * rb),
               (b[0] - nx * rb, b[1] - ny * rb), (a[0] - nx * ra, a[1] - ny * ra)], col)
    disc(dst, *a, ra, col)
    disc(dst, *b, rb, col)


SPLINE = []
for _i in range(5):
    for _t in np.linspace(0, 1, 6, endpoint=False):
        SPLINE.append((_i, 0.5 * np.array([-_t + 2 * _t ** 2 - _t ** 3, 2 - 5 * _t ** 2 + 3 * _t ** 3,
                                           _t + 4 * _t ** 2 - 3 * _t ** 3, -_t ** 2 + _t ** 3])))
SPINE_M = np.zeros((len(SPLINE) + 1, 6))
for _r, (_i, _w) in enumerate(SPLINE):
    for _k in range(4):
        SPINE_M[_r, min(5, max(0, _i - 1 + _k))] += _w[_k]
SPINE_M[-1, 5] = 1
SPINE_NODES = [TAIL2, TAIL1, HIP, MID, SHO, HEAD]
GIRTH = SPINE_M @ np.array([0.012, 0.075, 0.205, 0.225, 0.175, 0.085])


def draw_creature(dst, p, z, col, bulk, spikes, alive, detail, rim, blink=False):
    """p: screen positions of the joints; z: pixels per metre."""
    SMOOTH[0] = detail
    p = [(float(a), float(b)) for a, b in p]
    if not alive:
        col = tuple(int(c * 0.45 + 34) for c in col)
    dark, low, high = shade(col, 0.42), shade(col, 0.72), shade(col, 1.22)

    def leg(k, tone):
        r, kn, f = LEGS[k]
        hind = r == HIP
        a, b, c = p[r], p[kn], p[f]
        a = (a[0], a[1] + 0.04 * z)
        t, s = (0.125 if hind else 0.1) * z * bulk, 0.058 * z * bulk
        body = shade(col, tone)
        limb(dst, a, b, t, s, body)
        limb(dst, b, c, s, 0.036 * z, body)
        d = math.atan2(c[1] - b[1], c[0] - b[0]) - math.pi / 2       # foot at right angles to the shin
        d *= 0.45
        toe = (c[0] + math.cos(d) * 0.13 * z, c[1] + math.sin(d) * 0.13 * z + 0.012 * z)
        limb(dst, (c[0] - 0.02 * z, c[1]), toe, 0.042 * z, 0.026 * z, body)
        if detail:
            limb(dst, (a[0] - 0.02 * z, a[1] - 0.02 * z), ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2), t * 0.5, s * 0.45, shade(col, tone * 1.18))
            for q in (-0.25, 0.1):
                blob(dst, [(toe[0] - 2, toe[1] - 2), (toe[0] + 0.05 * z, toe[1] + q * 0.08 * z + 1), (toe[0] - 2, toe[1] + 3)], (44, 36, 34))

    leg(0, 0.5)
    leg(1, 0.5)
    mid = SPINE_M @ np.array([p[k] for k in SPINE_NODES])
    way = np.empty_like(mid)
    way[1:-1], way[0], way[-1] = mid[2:] - mid[:-2], mid[1] - mid[0], mid[-1] - mid[-2]
    way /= np.sqrt((way ** 2).sum(1))[:, None] + 1e-9
    nor = way[:, ::-1] * (1, -1)                               # points to the back of the animal
    g = GIRTH[:, None] * z * bulk
    if spikes > 0.08:
        for i in range(3, len(mid) - 3, 2):
            s = spikes * 0.3 * z * math.sin((i + 1) / len(mid) * math.pi) ** 0.8
            e, w = mid[i] + nor[i] * g[i] * 0.8, way[i] * 0.055 * z
            tip = mid[i] + nor[i] * (g[i] + s) - way[i] * s * 0.35
            blob(dst, [e - w, tip, e + w], shade((206, 120, 74), 1 if alive else 0.5))
    ng = nor * g
    tube = lambda up, down: (mid + ng * up).tolist() + (mid - ng * down)[::-1].tolist()
    blob(dst, tube(1.0, 1.0), low)
    if detail:
        blob(dst, tube(1.0, 0.55), shade(col, 0.88))
    blob(dst, tube(0.98, 0.1), col)
    if detail:
        blob(dst, tube(0.86, -0.38), high)
        for i in range(5, len(mid) - 5, 3):                          # stripes
            a, b = mid[i] + nor[i] * g[i] * 0.95, mid[i] - nor[i] * g[i] * 0.1 - way[i] * 0.05 * z
            blob(dst, [a - way[i] * 0.03 * z, a + way[i] * 0.03 * z, b], shade(col, 0.66))
        belly = [tuple(q) for q in (mid - nor * g * 0.98)[6:-3]]
        pygame.draw.aalines(dst, rim, False, [tuple(q) for q in mid + nor * g])
        pygame.draw.aalines(dst, dark, False, belly)
    # head
    hx, hy = p[HEAD]
    face = way[-1] * 0.45 + np.array((0.75, 0.1))
    face /= math.hypot(*face)
    up = np.array((face[1], -face[0]))
    pt = lambda f, u: (hx + (face[0] * f + up[0] * u) * z, hy + (face[1] * f + up[1] * u) * z)
    gape = 0.05 if not alive else 0.022
    blob(dst, [pt(-0.02, -0.04), pt(0.2, -0.065 - gape), pt(0.235, -0.04 - gape), pt(0.1, 0.0)], low)
    blob(dst, [pt(-0.11, 0.01), pt(-0.07, 0.09), pt(0.03, 0.115), pt(0.15, 0.075), pt(0.26, 0.045), pt(0.275, 0.0), pt(0.22, -0.03),
               pt(0.02, -0.045)], col)
    if detail:
        blob(dst, [pt(-0.06, 0.075), pt(0.03, 0.105), pt(0.15, 0.065), pt(0.05, 0.06)], high)
        disc(dst, *pt(0.235, 0.025), 0.009 * z, dark)
    ex, ey = pt(0.055, 0.055)
    if alive and not blink:
        disc(dst, ex, ey, 0.028 * z, (250, 226, 150))
        disc(dst, ex + 0.006 * z, ey, 0.014 * z, (20, 14, 14))
    else:
        pygame.draw.line(dst, dark, (ex - 0.025 * z, ey), (ex + 0.025 * z, ey), 2)
    leg(2, 0.92)
    leg(3, 0.92)
    SMOOTH[0] = True


# ---------------------------------------------------------------- landscape
def make_sky():
    y = np.linspace(0, 1, H)
    stops = [0, 0.25, 0.5, 0.68, 0.8, 1]
    cols = np.array([(26, 24, 52), (66, 42, 84), (156, 70, 86), (232, 122, 76), (252, 184, 104), (252, 200, 130)])
    img = np.repeat(np.stack([np.interp(y, stops, cols[:, c]) for c in range(3)], -1)[None], VW, 0)
    gx, gy = np.meshgrid(np.arange(VW), np.arange(H), indexing="ij")
    d = np.hypot(gx - 700, gy - 440)
    img += (np.exp(-d / 95) * 130)[..., None] * [1, 0.72, 0.4]
    img += (np.exp(-d / 330) * 60)[..., None] * [1, 0.5, 0.25]
    n = np.random.randint(0, 255, (9, 40, 3), np.uint8)              # streaky clouds
    n = pygame.surfarray.array3d(pygame.transform.smoothscale(pygame.surfarray.make_surface(n), (VW, H)))[..., 0] / 255
    cloud = np.clip((n - 0.56) * 2.4, 0, 0.6) * np.clip(1.1 - abs(y - 0.36) * 3, 0, 1)[None]
    img = img * (1 - cloud[..., None] * 0.6) + cloud[..., None] * 0.6 * np.array([255, 150, 120])
    img[d < 46] = (255, 240, 200)
    img += np.random.uniform(-2, 2, (VW, H, 1))
    s = pygame.surfarray.make_surface(np.clip(img, 0, 255).astype(np.uint8))
    for _ in range(130):
        x, q = random.randrange(VW), random.random() ** 1.6 * 230
        s.set_at((x, int(q)), shade((255, 236, 220), 0.5 + 0.5 * random.random()))
    return s.convert()


def make_ridge(base, tall, rough, col, haze, trees=0, seed=0):
    """A mountain layer that repeats every 2000 pixels."""
    rng = np.random.default_rng(seed)
    w = 2000
    x = np.arange(w)
    y = np.zeros(w)
    for k in range(1, 60):
        y += np.sin(2 * np.pi * k * x / w + rng.uniform(0, 6.28)) * rng.uniform(0.4, 1) / k ** rough
    y = base - (y - y.min()) / (y.max() - y.min()) * tall
    s = pygame.Surface((w, H), pygame.SRCALPHA)
    gy = np.arange(H)[None]
    inside = np.clip(gy - y[:, None] + 0.5, 0, 1)
    k = np.clip((gy - y[:, None]) / 260, 0, 1)[..., None]
    lit = np.clip(np.gradient(y), -1, 1)[:, None, None] * 10 * np.exp(-np.clip(gy - y[:, None], 0, 400) / 40)[..., None]
    img = np.array(col) * (1 - k) + np.array(haze) * k - lit
    pygame.surfarray.pixels3d(s)[:] = np.clip(img, 0, 255).astype(np.uint8)
    pygame.surfarray.pixels_alpha(s)[:] = (inside * 255).astype(np.uint8)
    for _ in range(trees):                                           # tree ferns
        tx = int(rng.integers(30, w - 30))
        h, ty = rng.uniform(40, 120), y[tx] + 8
        lean = rng.uniform(-10, 10)
        limb(s, (tx, ty), (tx + lean, ty - h), 4, 2, col)
        for a in np.linspace(-0.25, math.pi + 0.25, 11):
            r = h * rng.uniform(0.3, 0.45)
            pts = [(tx + lean + math.cos(a) * r * t, ty - h - math.sin(a) * r * t + 0.55 * r * t * t) for t in np.linspace(0, 1, 7)]
            pygame.draw.lines(s, col, False, pts, 3)
            for q in pts[1:]:
                pygame.draw.line(s, col, q, (q[0] - 2, q[1] + 9), 2)
    top = max(0, int(y.min()) - 190)                                 # keep only the part that can be seen
    return s.subsurface((0, top, w, min(H - top, 790 - top))).convert_alpha(), top


def glow_sprite(r, col):
    x = np.arange(-r, r) + 0.5
    d = np.hypot(x[:, None], x[None]) / r
    v = np.clip(1 - d, 0, 1)[..., None] ** 2 * np.array(col)
    return pygame.surfarray.make_surface(v.astype(np.uint8)).convert()


def rock_texture():
    rng = np.random.default_rng(6)

    def noise(cw, ch):
        g = rng.integers(0, 255, (1000 // cw, 420 // ch), np.uint8)
        g = np.pad(g, ((0, 1), (0, 1)), "wrap")
        s = pygame.surfarray.make_surface(np.repeat(g[..., None], 3, 2))
        s = pygame.transform.smoothscale(s, (1000 + cw, 420 + ch))
        return pygame.surfarray.array3d(s)[:1000, :420, 0] / 255 - 0.5

    depth = np.linspace(0, 1, 420)[None, :, None]
    layer = np.sin(np.arange(420)[None] * 0.09 + noise(100, 60) * 9)
    v = 1 + 0.5 * noise(50, 14) + 0.35 * noise(10, 6) + 0.2 * (rng.random((1000, 420)) - 0.5) + 0.12 * layer
    img = (np.array((98, 66, 58)) * (1 - depth) + np.array((30, 20, 30)) * depth) * v[..., None]
    m = np.clip(np.minimum(np.arange(1000), np.arange(1000)[::-1]) / 200, 0, 1)[:, None, None]    # hide the seam
    img = img * m + np.roll(img, 500, 0) * (1 - m)
    return pygame.surfarray.make_surface(np.clip(img, 0, 255).astype(np.uint8)).convert()


# ---------------------------------------------------------------- dashboard
def text(dst, font, s, pos, col=INK, right=False):
    img = font.render(s, True, col)
    dst.blit(img, (pos[0] - img.get_width() if right else pos[0], pos[1]))


def card(dst, f, title, x, y, w, h):
    pygame.draw.rect(dst, CARD, (x, y, w, h), border_radius=7)
    text(dst, f["s"], title, (x + 10, y + 6), DIM)


def draw_panel(dst, f, herd, train, lead, speed, paused):
    x0, x1 = VW + 18, W - 18
    pygame.draw.rect(dst, BACK, (VW, 0, PANEL, H))
    text(dst, f["s"], "CHAMPIONS RACE" if herd.labels else "GENERATION", (x0, 14), DIM)
    text(dst, f["xl"], str(train.gen), (x0, 24))
    rows = [("Still standing", f"{herd.alive.sum()} / {len(herd.p)}", INK), ("Leader", f"{herd.dist[lead]:.1f} m", GOLD),
            ("Record", f"{train.record:.1f} m", GREEN),
            ("Lava speed", f"{herd.lava_speed() * 3.6:.1f} km/h", RED)]
    for i, (a, b, col) in enumerate(rows):
        text(dst, f["m"], a, (x0 + 150, 16 + i * 22), DIM)
        text(dst, f["m"], b, (x1, 16 + i * 22), col, True)
    # the leader's body, as its genes built it
    card(dst, f, "LEADER'S BODY", x0, 112, 210, 168)
    p = herd.p[lead]
    mid = (p[HIP] + p[SHO]) / 2
    old = dst.get_clip()
    dst.set_clip((x0, 132, 210, 148))
    q = np.c_[x0 + 100 + (p[:, 0] - mid[0]) * 62, 200 - (p[:, 1] - mid[1]) * 62]
    draw_creature(dst, q, 62, family_color(herd.founder[lead]), herd.bulk[lead], herd.spikes[lead], herd.alive[lead], True, (255, 214, 170))
    for a, b in BONES[:3] + BONES[9:]:                               # x-ray
        pygame.draw.aaline(dst, (255, 246, 232), q[a], q[b])
    for j, (pivot, *_rest) in enumerate(JOINTS):
        k = abs(float(herd.out[lead, j]))
        pygame.draw.circle(dst, (255, int(230 - 150 * k), int(190 - 150 * k)), q[pivot], 2 + 3 * k)
    dst.set_clip(old)
    # running order
    card(dst, f, "FURTHEST", x0 + 218, 112, 146, 168)
    top = max(8.0, float(herd.dist.max()))
    for k, i in enumerate(herd.dist.argsort()[::-1][:6]):
        y = 136 + k * 23
        name = herd.labels[i] if herd.labels else f"{herd.dist[i]:.1f} m"
        text(dst, f["s"], name, (x0 + 228, y), INK if herd.alive[i] else DIM)
        pygame.draw.rect(dst, (56, 48, 56), (x0 + 290, y + 5, 64, 6), border_radius=3)
        pygame.draw.rect(dst, family_color(herd.founder[i], 1.1 if herd.alive[i] else 0.6), (x0 + 290, y + 5, 64 * max(0, herd.dist[i]) / top, 6), border_radius=3)
    # brain
    card(dst, f, "LEADER'S BRAIN", x0, 288, 364, 190)
    ins = [(x0 + 84, 316 + i * 15) for i in range(N_IN)]
    hids = [(x0 + 186, 318 + i * 16) for i in range(N_HID)]
    outs = [(x0 + 280, 322 + i * 19) for i in range(N_OUT)]
    for w, src, sp, dp in ((herd.w1[lead], herd.inp[lead], ins, hids), (herd.w2[lead], herd.hid[lead], hids, outs)):
        for i, b in enumerate(dp):
            for j, a in enumerate(sp):
                v = float(w[i, j] * src[j])
                k = min(1, abs(v) * 0.7)
                if k < 0.12:
                    continue
                base = GOLD if v > 0 else BLUE
                pygame.draw.aaline(dst, [int(34 + (c - 34) * k) for c in base], a, b)
                if k > 0.6:
                    t = (herd.ticks * 0.035 + i * 0.13 + j * 0.29) % 1
                    pygame.draw.circle(dst, base, (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t), 2)
    for pts, vals in ((ins, herd.inp[lead]), (hids, herd.hid[lead]), (outs, herd.out[lead])):
        for a, v in zip(pts, vals):
            k = min(1, abs(float(v)))
            pygame.draw.circle(dst, [int(44 + (c - 44) * k) for c in (GOLD if v >= 0 else BLUE)], a, 5)
            pygame.draw.circle(dst, (150, 140, 140), a, 5, 1)
    for a, s in zip(ins, ("rhythm", "", "tilt", "spin", "height", "speed", "bounce", "foot 1", "foot 2", "foot 3", "foot 4")):
        text(dst, f["xs"], s, (a[0] - 10, a[1] - 7), DIM, True)
    for a, s in zip(outs, ("far hip", "far knee", "far shoulder", "far elbow", "hip", "knee", "shoulder", "elbow")):
        text(dst, f["xs"], s, (a[0] + 10, a[1] - 7), DIM)
    # footprints over time: a real gait shows up as a regular pattern
    card(dst, f, "FOOTSTEPS", x0, 486, 364, 76)
    seen = herd.steps_seen[-282:]
    for k, name in enumerate(("hind", "front", "hind", "front")):
        text(dst, f["xs"], name, (x0 + 10, 505 + k * 13), DIM)
        start = None
        for t in range(len(seen) + 1):
            on = t < len(seen) and seen[t][lead, k]
            if on and start is None:
                start = t
            elif not on and start is not None:
                pygame.draw.rect(dst, GOLD if k > 1 else (176, 118, 60), (x0 + 58 + start, 507 + k * 13, max(2, t - start), 8), border_radius=3)
                start = None
    # learning curve
    card(dst, f, "DISTANCE", x0, 570, 178, 184)
    text(dst, f["xs"], "best", (x0 + 122, 577), GOLD, True)
    text(dst, f["xs"], "middle", (x0 + 168, 577), BLUE, True)
    box = pygame.Rect(x0 + 10, 600, 158, 142)
    hist = [(0, 0)] + train.history
    top = max(5.0, max(h[0] for h in hist)) * 1.1
    unit = next(u for u in (1, 2, 5, 10, 20, 50, 100, 200) if top / u <= 5)
    for m in range(unit, int(top) + 1, unit):
        y = box.bottom - m / top * box.h
        pygame.draw.line(dst, (58, 50, 58), (box.x, y), (box.right, y))
        text(dst, f["xs"], f"{m} m", (box.x, y - 13), DIM)
    for ch, col in ((1, BLUE), (0, GOLD)):
        pts = [(box.x + i * box.w / max(10, len(hist) - 1), box.bottom - max(0, h[ch]) / top * box.h) for i, h in enumerate(hist)]
        if len(pts) > 1:
            pygame.draw.lines(dst, col, False, pts, 2)
    # which family of the first generation survives
    card(dst, f, "FAMILIES OVER TIME", x0 + 186, 570, 178, 184)
    fam = (train.families + [np.sort(train.founder)])[-158:]
    bw, bh = 158 / max(12, len(fam)), 142 / N_POP
    for i, col in enumerate(fam):
        start = 0
        for j in range(1, len(col) + 1):
            if j == len(col) or col[j] != col[start]:
                pygame.draw.rect(dst, family_color(col[start]), (x0 + 196 + i * bw, 600 + start * bh, math.ceil(bw), math.ceil((j - start) * bh)))
                start = j
    text(dst, f["m"], "PAUSED" if paused else "Speed MAX" if speed == 0 else f"Speed {speed}x", (x0, 768), GOLD if paused or speed == 0 else INK)
    text(dst, f["s"], "SPACE pause   R start again", (x1, 771), DIM, True)


# ---------------------------------------------------------------- main
def main():
    global LAND, SLOPE
    pygame.init()
    screen = pygame.display.set_mode((W, H), pygame.SCALED | pygame.RESIZABLE)
    pygame.display.set_caption("Outrun the Lava")
    face = "helveticaneue,helvetica,arial"
    f = {"xs": pygame.font.SysFont(face, 11), "s": pygame.font.SysFont(face, 13), "m": pygame.font.SysFont(face, 17),
         "l": pygame.font.SysFont(face, 24), "xl": pygame.font.SysFont(face, 66, bold=True)}
    clock = pygame.time.Clock()
    sky, rock = make_sky(), rock_texture()
    ridges = [(make_ridge(520, 190, 1.5, (132, 74, 96), (236, 136, 96), 0, 1), 0.05),
              (make_ridge(570, 150, 1.4, (96, 52, 78), (196, 100, 88), 0, 2), 0.12),
              (make_ridge(610, 90, 1.5, (62, 36, 58), (120, 62, 68), 26, 3), 0.28),
              (make_ridge(640, 60, 1.6, (38, 24, 40), (62, 34, 46), 20, 5), 0.5)]
    lava_glow, ember_glow = glow_sprite(420, (255, 96, 24)), glow_sprite(14, (255, 140, 40))
    puff = pygame.Surface((64, 64), pygame.SRCALPHA)
    for r in range(32, 0, -1):
        pygame.draw.circle(puff, (190, 140, 116, int(110 * (1 - r / 32) ** 1.3)), (32, 32), r)
    puffs = {}
    view = pygame.Surface((VW, H))
    herd, race = Herd(), None
    bits, banner, speed_i, paused, hold, tick = [], None, 0, False, 0, 0
    cam = [0.0, 1.0]
    moon, late = False, 1

    def say(title, sub, ticks=170):
        nonlocal banner
        banner = [title, sub, ticks]

    def sx(x):
        return (x - cam[0]) * PPM + VW * 0.6

    def sy(y):
        return 600 - (y - cam[1]) * PPM

    while True:
        tick += 1
        sim = race or herd
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                pygame.quit()
                return
            if e.type == pygame.MOUSEBUTTONUP:
                sim.grab = None
            if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1 and e.pos[0] < VW:
                x, y = (e.pos[0] - VW * 0.6) / PPM + cam[0], (600 - e.pos[1]) / PPM + cam[1]
                d = np.hypot(sim.p[..., 0] - x, sim.p[..., 1] - y) + (~sim.alive)[:, None] * 99
                i, node = np.unravel_index(d.argmin(), d.shape)
                if d[i, node] < 0.6:
                    sim.grab = [int(i), int(node), x, y]
            if e.type == pygame.MOUSEMOTION and sim.grab:
                sim.grab[2:] = [(e.pos[0] - VW * 0.6) / PPM + cam[0], (600 - e.pos[1]) / PPM + cam[1]]
            if e.type != pygame.KEYDOWN:
                continue
            if race and e.key in (pygame.K_p, pygame.K_ESCAPE):
                race, banner = None, None
                bits.clear()
            elif e.key == pygame.K_ESCAPE:
                pygame.quit()
                return
            elif e.key == pygame.K_SPACE:
                paused = not paused
            elif e.key == pygame.K_UP:
                speed_i = min(len(SPEEDS) - 1, speed_i + 1)
            elif e.key == pygame.K_DOWN:
                speed_i = max(0, speed_i - 1)
            elif e.key == pygame.K_g:
                moon = not moon
                say("MOON GRAVITY" if moon else "EARTH GRAVITY", "everything they learned feels different now")
            elif e.key == pygame.K_r and not race:
                LAND, SLOPE = make_land()
                herd, hold = Herd(), 0
                bits.clear()
            elif e.key == pygame.K_p:
                if herd.gen < 4:
                    say("TOO EARLY", "let them reach generation 4 first")
                    continue
                last = herd.gen - 1
                pick = sorted({1, last} | {max(2, round(last * q)) for q in (0.15, 0.35, 0.65)})
                pick = [g for k, g in enumerate(pick) if k + 1 == len(pick) or not any(
                    np.array_equal(herd.album[g][0], herd.album[h][0]) for h in pick[k + 1:])]
                race = Herd([herd.album[g][0] for g in pick], [herd.album[g][1] for g in pick], [f"Gen {g}" for g in pick])
                speed_i, paused = 0, False
                bits.clear()
                say("RACE OF THE CHAMPIONS", "the best of each generation, side by side")
        sim = race or herd
        sim.gravity = 2.6 if moon else 9.8
        speed = SPEEDS[speed_i]
        if not paused:
            began = time.perf_counter()
            for _ in range(speed * late or 400):
                if hold and not race:
                    hold -= 1
                    if hold == 0:
                        herd.evolve()
                        bits.clear()
                        for title, sub in herd.news:
                            say(title, sub)
                        herd.news.clear()
                elif not sim.step():
                    if race:
                        if sim.ticks and not (banner and banner[2] > 10 ** 5):
                            k = int(sim.dist.argmax())
                            say(f"{sim.labels[k].upper()} WINS", f"{sim.dist[k]:.1f} metres. Press P to go back to training", 10 ** 6)
                        break
                    hold = 50 if speed else 1
                if speed == 0 and time.perf_counter() - began > 0.026:
                    break
            for x, y, burnt in sim.falls:
                for _ in range(26 if burnt else 9):
                    if burnt:
                        bits.append(["ember", x, y, random.uniform(-1.5, 3), random.uniform(0.5, 5), 1.0])
                    else:
                        bits.append(["dust", x + random.uniform(-.5, .5), height(x) + .05, random.uniform(-.8, .8), random.uniform(.1, .9), 1.0])
            sim.falls.clear()
            if len(sim.steps_seen) > 1 and speed:                    # dust where feet land
                for i, k in np.argwhere(sim.steps_seen[-1] & ~sim.steps_seen[-2]):
                    x, y = sim.p[i, FEET[k]]
                    if sim.alive[i] and random.random() < 0.6:
                        bits.append(["dust", x, y, random.uniform(-.5, .1), random.uniform(.1, .5), 0.6])
            front = sx(sim.lava)
            if front > -60:
                for _ in range(3):
                    bits.append(["ember", sim.lava + random.uniform(-3, 0.2), height(sim.lava) + random.uniform(.2, 3.4),
                                 random.uniform(-.3, 1.4), random.uniform(.8, 3.2), random.uniform(.5, 1)])

        # camera
        lead = sim.leader()
        x = sim.p[lead, HIP, 0] if sim.alive.any() else sim.dist[lead]
        ease = 0.25 if speed == 0 else 0.07
        cam[0] += (x - cam[0]) * ease
        cam[1] += (height(cam[0]) + 0.75 - cam[1]) * 0.08
        # sky and mountains
        view.blit(sky, (0, 0))
        for (img, top), k in ridges:
            off = -int(cam[0] * PPM * k) % 2000
            for x in (off - 2000, off):
                if x < VW and x + 2000 > 0:
                    view.blit(img, (x, top + int((cam[1] - 0.8) * PPM * k * 0.5)))
        # ground
        xs = np.arange(-8, VW + 9, 8)
        wx = (xs - VW * 0.6) / PPM + cam[0]
        ys = sy(land_at(wx)[0])
        off = -int(cam[0] * PPM) % 1000
        for i in range(len(xs) - 1):                                 # strips of rock that follow the hills
            x, y = int(xs[i]), int(min(ys[i], ys[i + 1]))
            u = (x - off) % 1000
            view.blit(rock, (x, y), (u, 0, min(8, 1000 - u), H - y))
            if u > 992:
                view.blit(rock, (x + 1000 - u, y), (0, 0, u - 992, H - y))
        sky_side = [(xs[0], ys[0])] + list(zip(xs, ys))
        pygame.draw.lines(view, (74, 78, 44), False, [(a, b + 3) for a, b in sky_side], 9)
        pygame.draw.lines(view, (168, 142, 74), False, sky_side, 3)
        for k in range(int((cam[0] - 8.2) * 7), int((cam[0] + 5.6) * 7)):    # grass, always the same blades in the same place
            q = (k * 7919) % 101 / 101
            gx = k / 7 + q * 0.12
            if gx < sim.lava:
                continue
            a, b = sx(gx), sy(height(gx)) + 3
            tall = 5 + 11 * ((k * 104729) % 97 / 97) ** 2
            sway = math.sin(tick * 0.04 + gx * 1.3) * tall * 0.18
            col = (112, 108, 54) if q < 0.5 else (176, 140, 72)
            for lean in (-3, 1, 4):
                pygame.draw.aaline(view, col, (a + lean * 0.5, b), (a + lean + sway, b - tall))
        for m in range(max(0, int((cam[0] - 8) // 5) * 5), int(cam[0] + 7), 5):   # distance posts
            a, b = sx(m), sy(height(m))
            pygame.draw.line(view, (60, 42, 40), (a, b + 2), (a, b - 34), 4)
            sign = f["s"].render(f"{m} m", True, (52, 36, 32))
            r = sign.get_rect(center=(a, b - 44)).inflate(12, 5)
            pygame.draw.rect(view, (226, 190, 140), r, border_radius=3)
            view.blit(sign, sign.get_rect(center=r.center))
        # creatures: the fallen first, the leader last
        order = [i for i in range(len(sim.p)) if not sim.alive[i]] + [i for i in range(len(sim.p)) if sim.alive[i] and i != lead]
        order += [lead] if sim.alive[lead] else []
        for i in order:
            px = sx(sim.p[i, HIP, 0])
            if sim.burnt[i] or not -170 < px < VW + 170:
                continue
            q = np.c_[sx(sim.p[i, :, 0]), sy(sim.p[i, :, 1])]
            gy = sy(height(sim.p[i, HIP, 0] + 0.4))
            size = (int(1.5 * PPM), 12)
            pygame.draw.ellipse(view, (44, 34, 30), (px - 22, gy - 3, size[0], 9))
            heat = min(1, max(0, 1 - (sim.p[i, HIP, 0] - sim.lava) / 6))
            rim = (255, int(214 - 90 * heat), int(170 - 120 * heat))
            draw_creature(view, q, PPM, family_color(sim.founder[i]), sim.bulk[i], sim.spikes[i], sim.alive[i],
                          i == lead or len(sim.p) < 9 or sim.alive.sum() < 14, rim, (tick + i * 37) % 190 < 6)
        # lava
        front = sx(sim.lava)
        if front > -420:
            g = 1 + 0.06 * math.sin(tick * 0.13)
            view.blit(lava_glow, (front - 420, sy(height(sim.lava)) - 520), special_flags=pygame.BLEND_RGB_ADD)
            for depth, col in ((0, (120, 26, 14)), (16, (196, 52, 14)), (38, (246, 104, 20)), (70, (255, 176, 52)), (104, (255, 214, 104)),
                               (140, (250, 158, 44)), (185, (232, 104, 24)), (245, (196, 62, 18))):
                pts = []
                base = sy(height(sim.lava)) + 26
                tall = 250 * g
                for k in range(41):
                    t = k / 40
                    wob = 13 * math.sin(t * 11 - tick * 0.09 + depth) + 7 * math.sin(t * 27 + tick * 0.15 + depth * 2)
                    curl = 46 * math.sin(t * math.pi * 0.95) + 34 * t ** 5
                    pts.append((front - 34 + curl + wob * (0.3 + t) - depth, base - t * (tall - depth * 0.8)))
                top = pts[-1]
                crest = [(top[0] - k * 26, top[1] + 12 * math.sin(k * 0.9 + tick * 0.08 + depth) + 9 * math.sin(k * 2.1 - tick * 0.11) - k * 1.6)
                         for k in range(1, 42)]
                blob(view, pts + crest + [(crest[-1][0], H), (front - 34 - depth, H)], col)
            for k in range(26):                                      # crust drifting on the surface
                a = front - 60 - (k * 97 + tick * 0.5) % 620
                b = sy(height(sim.lava)) - 190 + (k * 61) % 330
                r = 9 + (k * 13) % 19
                if a > -40:
                    blob(view, [(a + math.cos(q * 1.05 + k) * r * (1.6 + 0.3 * math.sin(q * 5 + k)), b + math.sin(q * 1.05 + k) * r * 0.6)
                                for q in range(6)], (112, 30, 18) if k % 3 else (74, 22, 18))
        # particles
        for b in bits:
            if not paused:
                b[1] += b[3] / 60
                b[2] += b[4] / 60
                b[4] -= (1.2 if b[0] == "ember" else -0.1) / 60
                b[5] -= 0.012 if b[0] == "ember" else 0.02
            a, c = sx(b[1]), sy(b[2])
            if b[5] <= 0 or not -40 < a < VW + 40:
                continue
            if b[0] == "ember":
                view.blit(ember_glow, (a - 14, c - 14), special_flags=pygame.BLEND_RGB_ADD)
                pygame.draw.circle(view, (255, int(120 + 110 * b[5]), int(120 * b[5])), (a, c), 1 + 1.6 * b[5])
            else:
                key = (int((10 + 34 * (1 - b[5])) / 3) * 3, int(b[5] * 10))
                if key not in puffs:
                    img = pygame.transform.smoothscale(puff, (key[0], key[0]))
                    img.fill((255, 255, 255, key[1] * 25), special_flags=pygame.BLEND_RGBA_MULT)
                    puffs[key] = img
                view.blit(puffs[key], (a - key[0] / 2, c - key[0] / 2))
        bits[:] = [b for b in bits if b[5] > 0][-420:]
        # labels
        if sim.alive.any() and not race:
            a, b = sx(sim.p[lead, HEAD, 0]), sy(sim.p[lead, HEAD, 1]) - 44
            pygame.draw.polygon(view, GOLD, [(a - 7, b), (a + 7, b), (a, b + 9)])
        if race:
            for i in range(len(sim.p)):
                a, b = sx(sim.p[i, HEAD, 0]), sy(sim.p[i, HEAD, 1])
                if not sim.burnt[i] and -30 < a < VW + 30:
                    tag = f["m"].render(sim.labels[i], True, INK if sim.alive[i] else (190, 170, 160))
                    r = tag.get_rect(center=(a, b - 42 - (i % 3) * 25)).inflate(12, 4)
                    pygame.draw.rect(view, BACK, r, border_radius=4)
                    view.blit(tag, tag.get_rect(center=r.center))
        if banner:
            banner[2] -= 0 if paused else 1
            strip = pygame.Surface((VW, 118), pygame.SRCALPHA)
            strip.fill((*BACK, 205))
            for font, line, col, y in (("xl", banner[0], GOLD, 44), ("l", banner[1], INK, 94)):
                img = f[font].render(line, True, col)
                strip.blit(img, img.get_rect(center=(VW / 2, y)))
            strip.set_alpha(int(255 * min(1, banner[2] / 30)))
            view.blit(strip, (0, 70))
            if banner[2] <= 0:
                banner = None
        pygame.draw.rect(view, BACK, (0, H - 28, VW, 28))
        x = 18
        for key, label, on in (("UP / DOWN", "speed", speed != 1), ("P", "race the champions", bool(race)), ("G", "moon gravity", moon),
                               ("DRAG", "pick one up", bool(sim.grab))):
            for line, col in ((key, GOLD), (label, GREEN if on else DIM)):
                img = f["s"].render(line, True, col)
                view.blit(img, (x, H - 22))
                x += img.get_width() + 7
            x += 24
        screen.blit(view, (0, 0))
        draw_panel(screen, f, sim, herd, lead, speed, paused)
        pygame.display.flip()
        late = min(3, max(1, round(clock.tick(60) * 0.06)))          # frames to catch up on if drawing was slow


if __name__ == "__main__":
    main()
