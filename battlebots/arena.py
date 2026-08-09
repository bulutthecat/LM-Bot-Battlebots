"""A batched, vectorised re-implementation of ``BattleBotArena``.

The point of this module is fidelity: the policy is trained here but deployed
inside the real Java arena, so every mechanic that the agent can feel has to
match.  The notable things the previous version of this project got wrong and
that are handled correctly here:

* ``BULLET_SPEED`` is 6, not 5.
* A bot has four bullet *slots*, not four rounds of ammunition.  A slot frees
  up only when its bullet leaves the arena or hits something, so a bullet
  fired across the full width of the arena ties up a slot for ~167 frames.
* Dead bots are not removed.  They stay on the field as tombstones that block
  movement *and* absorb bullets.  Half the tactics in this game are about
  tombstones.
* Bots are processed sequentially by index, so a bot can be blocked by a bot
  that already moved this frame.
* Newly fired bullets advance one step on the frame they are created.
* A bullet never hits its owner, and it is consumed by the *lowest-indexed*
  bot it overlaps -- which may be a tombstone standing in front of a live bot.
* The last bot standing is awarded survival points for the whole round, not
  just for the time actually played, which makes winning early worth a lot.

Known, deliberate deviation: the Java arena hands each bot a snapshot of the
live-bot array taken before the frame starts, but that array holds live
references, so bots late in the index order see opponents that have already
moved this frame.  Here every bot observes the same pre-frame snapshot.  The
difference is bounded by ``BOT_SPEED`` (3px) on a subset of opponents and the
index order is reshuffled every round anyway.
"""

from __future__ import annotations

import numpy as np

from . import constants as C


class BatchedArena:
    """``batch_size`` independent rounds of BattleBots, stepped in lockstep.

    All state is stored as ``(batch, bot)`` (or ``(batch, bot, slot)``) arrays
    so that a whole population of rounds advances with a handful of numpy ops.
    """

    def __init__(self, batch_size: int, num_bots: int = C.NUM_BOTS,
                 max_steps: int = C.MAX_STEPS, diagonal_spawn_prob: float = 0.5,
                 rng: np.random.Generator | None = None):
        self.B = int(batch_size)
        self.N = int(num_bots)
        self.K = C.NUM_BULLETS
        self.max_steps = int(max_steps)
        self.diagonal_spawn_prob = float(diagonal_spawn_prob)
        self.rng = rng if rng is not None else np.random.default_rng()

        B, N, K = self.B, self.N, self.K
        self.x = np.zeros((B, N), np.float32)
        self.y = np.zeros((B, N), np.float32)
        self.dead = np.zeros((B, N), bool)
        self.kills = np.zeros((B, N), np.int32)
        self.last_move = np.full((B, N), C.STAY, np.int8)

        self.bx = np.zeros((B, N, K), np.float32)
        self.by = np.zeros((B, N, K), np.float32)
        self.bvx = np.zeros((B, N, K), np.float32)
        self.bvy = np.zeros((B, N, K), np.float32)
        self.bactive = np.zeros((B, N, K), bool)

        self.t = np.zeros(B, np.int32)
        self.score = np.zeros((B, N), np.float32)

        self._move_dx = np.array(C.MOVE_DX, np.float32)
        self._move_dy = np.array(C.MOVE_DY, np.float32)
        self._flat_slot = np.arange(N * K)

        self.reset(np.ones(B, bool))

    # -- spawning ---------------------------------------------------------
    def reset(self, mask: np.ndarray) -> None:
        """Restart the rounds selected by ``mask`` (a boolean ``(batch,)``)."""
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            return
        n = idx.size
        N = self.N

        self.dead[idx] = False
        self.kills[idx] = 0
        self.last_move[idx] = C.STAY
        self.bactive[idx] = False
        self.t[idx] = 0
        self.score[idx] = 0.0

        # The real arena lines the bots up on a diagonal between rounds and
        # reshuffles which bot sits where.  Training on that alone would
        # overfit to one opening, so half the rounds start from scattered
        # positions instead.
        diagonal = self.rng.random(n) < self.diagonal_spawn_prob

        off_x = (C.RIGHT_EDGE - C.RADIUS * 4) / max(N - 1, 1)
        off_y = (C.BOTTOM_EDGE - C.RADIUS * 4) / max(N - 1, 1)
        steps = np.arange(N, dtype=np.float32)
        diag_x = C.RADIUS + steps * off_x
        diag_y = C.RADIUS + steps * off_y

        order = np.argsort(self.rng.random((n, N)), axis=1)
        dx = np.take_along_axis(np.broadcast_to(diag_x, (n, N)), order, 1)
        dy = np.take_along_axis(np.broadcast_to(diag_y, (n, N)), order, 1)

        # Scattered spawn: sample on a coarse grid so nobody starts overlapping.
        cols = max(N, 8)
        cell = self.rng.random((n, cols * 5)).argsort(axis=1)[:, :N]
        gx = (cell % cols).astype(np.float32)
        gy = (cell // cols).astype(np.float32)
        sx = C.MIN_X + gx * ((C.MAX_X - C.MIN_X) / (cols - 1))
        sy = C.MIN_Y + gy * ((C.MAX_Y - C.MIN_Y) / 4.0)

        pick = diagonal[:, None]
        self.x[idx] = np.where(pick, dx, sx).astype(np.float32)
        self.y[idx] = np.where(pick, dy, sy).astype(np.float32)

    # -- helpers ----------------------------------------------------------
    @property
    def alive(self) -> np.ndarray:
        return ~self.dead

    @property
    def num_alive(self) -> np.ndarray:
        return self.alive.sum(1)

    def shot_ok(self) -> np.ndarray:
        """``(batch, bot)`` -- True when at least one bullet slot is free."""
        return ~self.bactive.all(2)

    def centre(self) -> tuple[np.ndarray, np.ndarray]:
        return self.x + C.RADIUS, self.y + C.RADIUS

    # -- the frame --------------------------------------------------------
    def step(self, actions: np.ndarray):
        """Advance every round by one frame.

        ``actions`` is ``(batch, bot)`` of action indices.  Returns
        ``(reward, died_this_frame, round_over)``.
        """
        B, N, K = self.B, self.N, self.K
        alive_at_start = self.alive.copy()
        acts = np.where(alive_at_start, actions, C.STAY).astype(np.int64)
        self.last_move = np.where(alive_at_start, acts, self.last_move).astype(np.int8)

        reward = np.zeros((B, N), np.float32)

        # 1. Movement and firing, one bot at a time so that a bot can be
        #    blocked by a neighbour that already moved this frame.
        for i in range(N):
            a = acts[:, i]
            act_i = alive_at_start[:, i]

            moving = act_i & (a <= C.RIGHT)
            if moving.any():
                nx = self.x[:, i] + self._move_dx[a]
                ny = self.y[:, i] + self._move_dy[a]
                ddx = nx[:, None] - self.x
                ddy = ny[:, None] - self.y
                d2 = ddx * ddx + ddy * ddy
                d2[:, i] = np.inf
                blocked = (d2 < C.DIAMETER * C.DIAMETER).any(1)
                nx = np.where(blocked, self.x[:, i], nx)
                ny = np.where(blocked, self.y[:, i], ny)
                np.clip(nx, C.MIN_X, C.MAX_X, out=nx)
                np.clip(ny, C.MIN_Y, C.MAX_Y, out=ny)
                self.x[:, i] = np.where(moving, nx, self.x[:, i])
                self.y[:, i] = np.where(moving, ny, self.y[:, i])

            firing = act_i & (a >= C.FIREUP) & (a <= C.FIRERIGHT)
            if firing.any():
                free = ~self.bactive[:, i, :]
                slot = np.argmax(free, axis=1)
                can_fire = firing & free.any(1)
                if can_fire.any():
                    rows = np.flatnonzero(can_fire)
                    s = slot[rows]
                    d = a[rows]
                    px = self.x[rows, i]
                    py = self.y[rows, i]
                    # Exact spawn offsets from BattleBotArena's move switch.
                    bx = np.where(d == C.FIRELEFT, px - 1.0,
                         np.where(d == C.FIRERIGHT, px + C.DIAMETER + 1.0, px + C.RADIUS))
                    by = np.where(d == C.FIREUP, py - 1.0,
                         np.where(d == C.FIREDOWN, py + C.DIAMETER + 1.0, py + C.RADIUS))
                    vx = np.where(d == C.FIRELEFT, -C.BULLET_SPEED,
                         np.where(d == C.FIRERIGHT, C.BULLET_SPEED, 0.0))
                    vy = np.where(d == C.FIREUP, -C.BULLET_SPEED,
                         np.where(d == C.FIREDOWN, C.BULLET_SPEED, 0.0))
                    self.bx[rows, i, s] = bx
                    self.by[rows, i, s] = by
                    self.bvx[rows, i, s] = vx
                    self.bvy[rows, i, s] = vy
                    self.bactive[rows, i, s] = True

        # 2. Bullets move -- including the ones created above, exactly as the
        #    Java arena does (bots first, then every bullet).
        np.add(self.bx, self.bvx, out=self.bx, where=self.bactive)
        np.add(self.by, self.bvy, out=self.by, where=self.bactive)

        gone = ((self.bx < C.LEFT_EDGE) | (self.bx > C.RIGHT_EDGE) |
                (self.by < C.TOP_EDGE) | (self.by > C.BOTTOM_EDGE))
        self.bactive &= ~gone

        # 3. Bullet/bot collisions.
        cx, cy = self.centre()
        fbx = self.bx.reshape(B, N * K)
        fby = self.by.reshape(B, N * K)
        fact = self.bactive.reshape(B, N * K)
        owner = self._flat_slot // K

        ddx = fbx[:, :, None] - cx[:, None, :]
        ddy = fby[:, :, None] - cy[:, None, :]
        hit = (ddx * ddx + ddy * ddy) < (C.RADIUS * C.RADIUS)
        hit &= fact[:, :, None]
        hit &= (owner[None, :, None] != np.arange(N)[None, None, :])

        any_hit = hit.any(2)
        if any_hit.any():
            first_j = np.argmax(hit, axis=2)          # lowest-indexed bot struck
            self.bactive = (fact & ~any_hit).reshape(B, N, K)

            struck = np.where(any_hit, first_j, -1)
            for j in range(N):
                sel = struck == j
                victim = sel.any(1) & ~self.dead[:, j]
                if not victim.any():
                    continue
                killer = np.argmax(sel, axis=1) // K   # first bullet in arena order
                rows = np.flatnonzero(victim)
                self.dead[rows, j] = True
                self.kills[rows, killer[rows]] += 1
                reward[rows, killer[rows]] += C.KILL_SCORE

        # 4. Survival points for everybody who was alive during this frame.
        self.t += 1
        reward += alive_at_start * (C.POINTS_PER_SECOND / C.FRAMES_PER_SEC)

        died = alive_at_start & self.dead
        n_alive = self.num_alive
        over = (n_alive <= 1) | (self.t >= self.max_steps)

        # The arena hands the last bot standing survival points for the entire
        # round, so finishing the field off early is worth real money.
        lone = over & (n_alive == 1)
        if lone.any():
            remaining = (self.max_steps - self.t) / C.FRAMES_PER_SEC
            bonus = np.maximum(remaining, 0.0) * C.POINTS_PER_SECOND
            reward += (self.alive * lone[:, None]) * bonus[:, None]

        self.score += reward
        return reward, died, over

    # -- convenience for evaluation --------------------------------------
    def snapshot(self) -> dict:
        return {
            "x": self.x.copy(), "y": self.y.copy(), "dead": self.dead.copy(),
            "bx": self.bx.copy(), "by": self.by.copy(),
            "bvx": self.bvx.copy(), "bvy": self.bvy.copy(),
            "bactive": self.bactive.copy(),
            "last_move": self.last_move.copy(), "kills": self.kills.copy(),
        }
