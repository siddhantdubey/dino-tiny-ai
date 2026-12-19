"""Dino-runner clone: integer physics, one decision per frame at 60 fps. Constants in GAME.md.

All positions are fixed-point with 4 fractional bits (1 px = 16 units). The level (every obstacle,
its size and the gap after it) depends only on the seed and the frame number, never on the player.

State lives in two int64 arrays so the whole step can run under numba:
  S[0..]  see the S_* indices below
  O[k,:]  obstacle k (k < S[S_NOB]): x, w, h, elev, kind, gap
"""
import numpy as np
from numba import njit

FP = 16                       # fixed-point units per pixel
FPS = 60
VIEW_W = 320                  # px, the visible track
DINO_X = 24                   # px, left edge of the dino's hitbox
STAND_W, STAND_H = 18, 22     # px hitbox standing / in the air
DUCK_W, DUCK_H = 26, 13       # px hitbox ducking on the ground
JUMP_V = 80                   # units/frame upward at take-off (5 px/frame)
GRAVITY = 5                   # units/frame^2
FAST_FALL = 3                 # gravity multiplier while holding duck in the air
SPEED0 = 48                   # units/frame at the start (3 px/frame)
SPEED_MAX = 104               # units/frame (6.5 px/frame)
ACCEL_FRAMES = 128            # speed +1 unit/frame every this many frames
T_MAX_SPEED = (SPEED_MAX - SPEED0) * ACCEL_FRAMES   # 7168 frames, about 2:00
WIN_FRAMES = 10 * 60 * FPS    # 10 minutes at top speed
T_WIN = T_MAX_SPEED + WIN_FRAMES                    # 43168 frames, about 12:00
GAP_MIN_F, GAP_MAX_F = 36, 80   # gap after an obstacle, in frames of travel at the spawn speed
FIRST_X = VIEW_W + 40         # px, first obstacle's left edge at t = 0
FLYER_SPEED = 68              # flyers appear once speed >= this (4.25 px/frame)
SMALL_W, SMALL_H = 8, 17      # one small cactus
LARGE_W, LARGE_H = 12, 25     # one large cactus
FLYER_W, FLYER_H = 20, 12
FLYER_ELEV = (2, 15, 24)      # px from the ground to the flyer's underside: low / mid / high

K_SMALL, K_LARGE, K_FLY = 0, 1, 2

S_T, S_Y, S_VY, S_AIR, S_DUCK, S_FALL, S_DEAD, S_RNG, S_NOB, S_DIST, S_SPEED, S_NOBS, S_NX = range(13)
S_LEN = 13
MAXOB = 8
O_X, O_W, O_H, O_E, O_K, O_G = range(6)

INPUT_NAMES = ["dx", "w", "h", "elev", "speed", "y", "vy"]
M32 = 0xFFFFFFFF


@njit(cache=True)
def rng_next(S):
    """mulberry32: returns a uint32 (as int64); identical to the JS port."""
    s = (S[S_RNG] + 0x6D2B79F5) & M32
    S[S_RNG] = s
    z = s
    z = ((z ^ (z >> 15)) * (z | 1)) & M32
    z = (z ^ ((z + (((z ^ (z >> 7)) * (z | 61)) & M32)) & M32)) & M32
    return (z ^ (z >> 14)) & M32


@njit(cache=True)
def speed_at(t):
    v = SPEED0 + t // ACCEL_FRAMES
    return v if v < SPEED_MAX else SPEED_MAX


@njit(cache=True)
def spawn(S, O, x, speed):
    """Draw one obstacle (kind, size, the gap after it) and put it at x."""
    k = S[S_NOB]
    if speed >= FLYER_SPEED:
        r = rng_next(S) % 5
    else:
        r = rng_next(S) % 4
    if r <= 1:
        n = 1 + rng_next(S) % 3
        O[k, O_W] = n * SMALL_W * FP; O[k, O_H] = SMALL_H * FP; O[k, O_E] = 0; O[k, O_K] = K_SMALL
    elif r <= 3:
        n = 1 + rng_next(S) % 3
        O[k, O_W] = n * LARGE_W * FP; O[k, O_H] = LARGE_H * FP; O[k, O_E] = 0; O[k, O_K] = K_LARGE
    else:
        lvl = rng_next(S) % 3
        e = FLYER_ELEV[0]
        if lvl == 1:
            e = FLYER_ELEV[1]
        elif lvl == 2:
            e = FLYER_ELEV[2]
        O[k, O_W] = FLYER_W * FP; O[k, O_H] = FLYER_H * FP; O[k, O_E] = e * FP; O[k, O_K] = K_FLY
    O[k, O_X] = x
    O[k, O_G] = speed * (GAP_MIN_F + rng_next(S) % (GAP_MAX_F - GAP_MIN_F + 1))
    S[S_NOB] = k + 1
    S[S_NX] = x + O[k, O_W] + O[k, O_G]   # where the next obstacle will start


@njit(cache=True)
def reset(S, O, seed):
    for i in range(S_LEN):
        S[i] = 0
    S[S_RNG] = seed & M32
    S[S_SPEED] = SPEED0
    spawn(S, O, FIRST_X * FP, SPEED0)


@njit(cache=True)
def hits(y, air, duck, O, nob):
    """Does a dino at height y (units) with this posture overlap any obstacle?"""
    x0 = DINO_X * FP
    if duck == 1 and air == 0:
        w = DUCK_W * FP; h = DUCK_H * FP
    else:
        w = STAND_W * FP; h = STAND_H * FP
    for k in range(nob):
        ox = O[k, O_X]
        if ox < x0 + w and x0 < ox + O[k, O_W] and O[k, O_E] < y + h and y < O[k, O_E] + O[k, O_H]:
            return True
    return False


@njit(cache=True)
def move_dino(y, vy, air, action):
    """One frame of vertical motion. Returns y, vy, air, duck, fall."""
    duck = 0; fall = 0
    if air == 0:
        if action == 1:
            vy = JUMP_V; air = 1
        elif action == 2:
            duck = 1
    else:
        if action == 2:
            fall = 1
    if air == 1:
        y += vy
        vy -= GRAVITY * FAST_FALL if fall == 1 else GRAVITY
        if y <= 0:
            y = 0; vy = 0; air = 0
    return y, vy, air, duck, fall


@njit(cache=True)
def scroll(S, O):
    """Move the world one frame: obstacles slide left, passed ones drop off, new ones spawn."""
    sp = speed_at(S[S_T])
    S[S_SPEED] = sp
    nob = S[S_NOB]
    for k in range(nob):
        O[k, O_X] -= sp
    S[S_NX] -= sp
    # drop obstacles that are fully off the left edge (they are ordered by x)
    drop = 0
    while drop < nob and O[drop, O_X] + O[drop, O_W] <= 0:
        drop += 1
    if drop > 0:
        for k in range(nob - drop):
            for c in range(6):
                O[k, c] = O[k + drop, c]
        nob -= drop
        S[S_NOB] = nob
        S[S_NOBS] += drop
    while S[S_NX] < VIEW_W * FP:
        spawn(S, O, S[S_NX], sp)
    S[S_DIST] += sp


@njit(cache=True)
def step(S, O, action):
    """Apply action (0 nothing, 1 jump, 2 duck), advance one frame. Returns True if the dino died."""
    y, vy, air, duck, fall = move_dino(S[S_Y], S[S_VY], S[S_AIR], action)
    S[S_Y] = y; S[S_VY] = vy; S[S_AIR] = air; S[S_DUCK] = duck; S[S_FALL] = fall
    scroll(S, O)
    S[S_T] += 1
    if hits(y, air, duck, O, S[S_NOB]):
        S[S_DEAD] = 1
        return True
    return False


@njit(cache=True)
def next_obstacle(S, O):
    """Index of the first obstacle whose right edge is still right of the dino's left edge."""
    x0 = DINO_X * FP
    for k in range(S[S_NOB]):
        if O[k, O_X] + O[k, O_W] > x0:
            return k
    return -1


@njit(cache=True)
def observe(S, O, out):
    """All 7 inputs, scaled to roughly [-1, 2]."""
    k = next_obstacle(S, O)
    if k < 0:                       # nothing on screen yet: report an empty track far ahead
        out[0] = (S[S_NX] - (DINO_X + STAND_W) * FP) / (100.0 * FP)
        out[1] = 0.0; out[2] = 0.0; out[3] = 0.0
        out[4] = S[S_SPEED] / 64.0; out[5] = S[S_Y] / (20.0 * FP); out[6] = S[S_VY] / 80.0
        return
    out[0] = (O[k, O_X] - (DINO_X + STAND_W) * FP) / (100.0 * FP)   # dx: gap to it, /100 px
    out[1] = O[k, O_W] / (20.0 * FP)                                # w, /20 px
    out[2] = O[k, O_H] / (20.0 * FP)                                # h, /20 px
    out[3] = O[k, O_E] / (20.0 * FP)                                # elev of its underside, /20 px
    out[4] = S[S_SPEED] / 64.0                                      # speed, /4 px per frame
    out[5] = S[S_Y] / (20.0 * FP)                                   # dino height, /20 px
    out[6] = S[S_VY] / 80.0                                         # vertical speed, /take-off speed


# ---------------- policies ----------------
# A net is: sizes [n_in, h1, ..., 2], theta = per layer W (row-major, in x out) then b.
# Output: jump if o0 > 0, else duck if o1 > 0, else nothing.

@njit(cache=True)
def net_act(theta, sizes, x, buf_a, buf_b):
    n_in = sizes[0]
    for i in range(n_in):
        buf_a[i] = x[i]
    p = 0
    L = len(sizes) - 1
    for l in range(L):
        ni = sizes[l]; no = sizes[l + 1]
        for j in range(no):
            buf_b[j] = theta[p + ni * no + j]
        for i in range(ni):
            xi = buf_a[i]
            if xi != 0.0:
                base = p + i * no
                for j in range(no):
                    buf_b[j] += xi * theta[base + j]
        p += ni * no + no
        if l < L - 1:
            for j in range(no):
                buf_a[j] = np.tanh(buf_b[j])
        else:
            for j in range(no):
                buf_a[j] = buf_b[j]
    if buf_a[0] > 0:
        return 1
    if buf_a[1] > 0:
        return 2
    return 0


@njit(cache=True)
def run_net(theta, sizes, inputs, seed, max_frames, start_t):
    """Play one episode. Returns frames survived (== max_frames if it never died)."""
    S = np.zeros(S_LEN, np.int64); O = np.zeros((MAXOB, 6), np.int64)
    reset(S, O, seed)
    if start_t > 0:
        S[S_T] = start_t
        S[S_SPEED] = speed_at(start_t)
    full = np.zeros(7); x = np.zeros(len(inputs))
    m = 0
    for s in sizes:
        if s > m:
            m = s
    ba = np.zeros(m); bb = np.zeros(m)
    for f in range(max_frames):
        observe(S, O, full)
        for i in range(len(inputs)):
            x[i] = full[inputs[i]]
        a = net_act(theta, sizes, x, ba, bb)
        if step(S, O, a):
            return f + 1
    return max_frames


@njit(cache=True)
def rule_act(S, O, k_jump, k_duck, x_extra):
    """Hand rule. Jump when the next obstacle is within k_jump*speed px + x_extra and is low
    enough to hit a standing dino; duck (hold) under a mid flyer within k_duck*speed px,
    and duck in the air (fast fall) once the obstacle is behind the dino's front."""
    k = next_obstacle(S, O)
    if k < 0:
        return 0
    dx = (O[k, O_X] - (DINO_X + STAND_W) * FP) / FP
    sp = S[S_SPEED] / FP
    e = O[k, O_E] / FP
    if e >= STAND_H:            # high flyer: a standing dino passes under it
        return 0
    if e >= DUCK_H:             # mid flyer: duck under it
        if dx < k_duck * sp:
            return 2
        return 0
    if dx < k_jump * sp + x_extra:
        return 1
    return 0


@njit(cache=True)
def run_rule(seed, max_frames, start_t, kind, k_jump, k_duck, x_extra):
    """kind 0: the brief's rule, jump when ANY obstacle is within k_jump*speed.
    kind 1: rule_act (jump / duck by obstacle elevation)."""
    S = np.zeros(S_LEN, np.int64); O = np.zeros((MAXOB, 6), np.int64)
    reset(S, O, seed)
    if start_t > 0:
        S[S_T] = start_t
        S[S_SPEED] = speed_at(start_t)
    for f in range(max_frames):
        if kind == 0:
            k = next_obstacle(S, O)
            a = 0
            if k >= 0:
                dx = (O[k, O_X] - (DINO_X + STAND_W) * FP) / FP
                a = 1 if dx < k_jump * S[S_SPEED] / FP + x_extra else 0
        else:
            a = rule_act(S, O, k_jump, k_duck, x_extra)
        if step(S, O, a):
            return f + 1
    return max_frames


def sizes_for(arch, n_in):
    """'lin' -> [n,2]; '1x3' -> [n,3,2]; '2x8' -> [n,8,8,2]."""
    if arch == "lin":
        return [n_in, 2]
    L, H = arch.split("x")
    return [n_in] + [int(H)] * int(L) + [2]


def n_params(sizes):
    return sum(a * b + b for a, b in zip(sizes[:-1], sizes[1:]))


class Game:
    """Python wrapper around the jitted step, for tracing, rendering and the JS cross-check."""
    def __init__(self, seed):
        self.S = np.zeros(S_LEN, np.int64); self.O = np.zeros((MAXOB, 6), np.int64)
        reset(self.S, self.O, seed)
        self.seed = seed
        self.x = np.zeros(7)

    def obs(self):
        observe(self.S, self.O, self.x)
        return self.x.copy()

    def step(self, a):
        return step(self.S, self.O, a)

    @property
    def t(self): return int(self.S[S_T])
    @property
    def dead(self): return bool(self.S[S_DEAD])

    def obstacles(self):
        n = int(self.S[S_NOB])
        return [tuple(int(v) for v in self.O[k]) for k in range(n)]


# ---------------- batch evaluation (parallel over seeds) ----------------
from numba import prange


@njit(cache=True, parallel=True)
def eval_net(theta, sizes, inputs, seeds, max_frames, start_t):
    out = np.zeros(len(seeds), np.int64)
    for i in prange(len(seeds)):
        out[i] = run_net(theta, sizes, inputs, seeds[i], max_frames, start_t)
    return out


@njit(cache=True, parallel=True)
def eval_rule(seeds, max_frames, kind, k_jump, k_duck, x_extra):
    out = np.zeros(len(seeds), np.int64)
    for i in prange(len(seeds)):
        out[i] = run_rule(seeds[i], max_frames, 0, kind, k_jump, k_duck, x_extra)
    return out


def evaluate(theta, sizes, inputs, seeds, max_frames=T_WIN, start_t=0):
    return eval_net(np.asarray(theta, np.float64), np.asarray(sizes, np.int64), np.asarray(inputs, np.int64),
                    np.asarray(seeds, np.int64), max_frames, start_t)


# ---------------- training signal: deaths with respawn ----------------
# A crash marks that obstacle as a ghost (no more collisions with it) and play continues, so the
# fitness counts how many obstacles out of a fixed stretch the policy fails, instead of stopping at
# the first failure. Only used for training; every reported number uses the real game.

@njit(cache=True)
def hit_index(y, air, duck, O, nob):
    x0 = DINO_X * FP
    if duck == 1 and air == 0:
        w = DUCK_W * FP; h = DUCK_H * FP
    else:
        w = STAND_W * FP; h = STAND_H * FP
    for k in range(nob):
        if O[k, O_K] >= 10:
            continue
        ox = O[k, O_X]
        if ox < x0 + w and x0 < ox + O[k, O_W] and O[k, O_E] < y + h and y < O[k, O_E] + O[k, O_H]:
            return k
    return -1


@njit(cache=True)
def run_net_deaths(theta, sizes, inputs, seed, frames, start_t):
    S = np.zeros(S_LEN, np.int64); O = np.zeros((MAXOB, 6), np.int64)
    reset(S, O, seed)
    if start_t > 0:
        S[S_T] = start_t
        S[S_SPEED] = speed_at(start_t)
    full = np.zeros(7); x = np.zeros(len(inputs))
    m = 0
    for s in sizes:
        if s > m:
            m = s
    ba = np.zeros(m); bb = np.zeros(m)
    deaths = 0
    for f in range(frames):
        observe(S, O, full)
        for i in range(len(inputs)):
            x[i] = full[inputs[i]]
        a = net_act(theta, sizes, x, ba, bb)
        y, vy, air, duck, fall = move_dino(S[S_Y], S[S_VY], S[S_AIR], a)
        S[S_Y] = y; S[S_VY] = vy; S[S_AIR] = air; S[S_DUCK] = duck; S[S_FALL] = fall
        scroll(S, O)
        S[S_T] += 1
        k = hit_index(y, air, duck, O, S[S_NOB])
        if k >= 0:
            deaths += 1
            O[k, O_K] += 10
    return deaths


@njit(cache=True, parallel=True)
def eval_deaths(theta, sizes, inputs, seeds, frames, starts):
    out = np.zeros(len(seeds), np.int64)
    for i in prange(len(seeds)):
        out[i] = run_net_deaths(theta, sizes, inputs, seeds[i], frames, starts[i])
    return out


@njit(cache=True)
def run_net_hash(theta, sizes, inputs, seed, max_frames):
    """Frames survived and a hash of the whole action sequence (for 'plays identically' checks)."""
    S = np.zeros(S_LEN, np.int64); O = np.zeros((MAXOB, 6), np.int64)
    reset(S, O, seed)
    full = np.zeros(7); x = np.zeros(len(inputs))
    m = 0
    for s in sizes:
        if s > m:
            m = s
    ba = np.zeros(m); bb = np.zeros(m)
    h = np.int64(1469598103934665603)
    for f in range(max_frames):
        observe(S, O, full)
        for i in range(len(inputs)):
            x[i] = full[inputs[i]]
        a = net_act(theta, sizes, x, ba, bb)
        h = (h ^ (a + 1)) * np.int64(1099511628211)
        if step(S, O, a):
            return f + 1, h
    return max_frames, h


@njit(cache=True, parallel=True)
def eval_hash(theta, sizes, inputs, seeds, max_frames):
    fr = np.zeros(len(seeds), np.int64); hs = np.zeros(len(seeds), np.int64)
    for i in prange(len(seeds)):
        a, b = run_net_hash(theta, sizes, inputs, seeds[i], max_frames)
        fr[i] = a; hs[i] = b
    return fr, hs


def play_hash(theta, sizes, inputs, seeds, max_frames=T_WIN):
    return eval_hash(np.asarray(theta, np.float64), np.asarray(sizes, np.int64), np.asarray(inputs, np.int64),
                     np.asarray(seeds, np.int64), max_frames)


@njit(cache=True)
def first_divergence(t1, t2, sizes, inputs, seed, max_frames):
    """Play net t1; at every frame also ask t2. Returns the first frame where they disagree, or -1
    if they choose the same action on every frame until t1's run ends."""
    S = np.zeros(S_LEN, np.int64); O = np.zeros((MAXOB, 6), np.int64)
    reset(S, O, seed)
    full = np.zeros(7); x = np.zeros(len(inputs))
    m = 0
    for s in sizes:
        if s > m:
            m = s
    ba = np.zeros(m); bb = np.zeros(m)
    for f in range(max_frames):
        observe(S, O, full)
        for i in range(len(inputs)):
            x[i] = full[inputs[i]]
        a = net_act(t1, sizes, x, ba, bb)
        b = net_act(t2, sizes, x, ba, bb)
        if a != b:
            return f
        if step(S, O, a):
            return -1
    return -1


@njit(cache=True, parallel=True)
def divergences(t1, t2, sizes, inputs, seeds, max_frames):
    out = np.zeros(len(seeds), np.int64)
    for i in prange(len(seeds)):
        out[i] = first_divergence(t1, t2, sizes, inputs, seeds[i], max_frames)
    return out


def same_play(t1, t2, sizes, inputs, seeds, max_frames=T_WIN):
    """True if t2 picks the same action as t1 on every frame of t1's runs on these seeds
    (then the runs are identical frame for frame)."""
    seeds = np.asarray(seeds, np.int64)
    for i in range(0, len(seeds), 20):     # chunks, so a mismatch stops early
        d = divergences(np.asarray(t1, np.float64), np.asarray(t2, np.float64), np.asarray(sizes, np.int64),
                        np.asarray(inputs, np.int64), seeds[i:i + 20], max_frames)
        if (d >= 0).any():
            return False
    return True
