"""Scripted sparring partners.

``RandBotScript`` and ``DroneScript`` are line-by-line ports of the arena's
own ``RandBot`` and ``Drone``, because those are literally the bots that fill
every empty slot in ``BattleBotArena.fullReset()`` -- whatever the tournament
looks like, most of the field is these two.  Two details that matter and that
are easy to miss when reading the Java:

* ``moveCount >= 30+(int)Math.random()*60`` parses as
  ``30 + (((int)Math.random()) * 60)``, and ``(int)Math.random()`` is always 0.
  RandBot therefore re-rolls every 30 frames exactly, never 30-90.
* RandBot deliberately burns CPU (``Thread.sleep``) and roughly seven in ten
  of them overheat partway through a round, freezing in place as live,
  shootable, movement-blocking obstacles.  Modelling that changes the shape of
  the endgame a lot, so it is modelled here.

``HunterScript`` is not from the starter kit; it is a hand-written aggressive
bot used to give the learner something that actually shoots back.
"""

from __future__ import annotations

import numpy as np

from . import constants as C

RANDBOT, DRONE, HUNTER = 0, 1, 2
NUM_SCRIPTS = 3


class ScriptedBots:
    """All scripted behaviours, evaluated for every slot in every round.

    Computing all three for all slots and letting the caller pick is wasteful
    on paper but it is a handful of numpy ops on a (batch, bot) array, which
    is far cheaper than looping over slots in Python.
    """

    def __init__(self, batch: int, num_bots: int, rng: np.random.Generator):
        self.B, self.N = batch, num_bots
        self.rng = rng
        shape = (batch, num_bots)

        # RandBot
        self.rb_move = np.zeros(shape, np.int64)
        self.rb_count = np.zeros(shape, np.int64)
        self.rb_cpu_left = np.zeros(shape, np.float32)

        # Drone
        self.dr_move = np.zeros(shape, np.int64)
        self.dr_count = np.zeros(shape, np.int64)
        self.dr_last_x = np.zeros(shape, np.float32)
        self.dr_last_y = np.zeros(shape, np.float32)

        # Shared: overheated bots stop being asked for moves by the arena.
        self.overheated = np.zeros(shape, bool)

        self.reset(np.ones(batch, bool))

    def reset(self, mask: np.ndarray) -> None:
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            return
        n, N = idx.size, self.N
        r = self.rng

        self.rb_move[idx] = C.UP
        self.rb_count[idx] = 99

        # RandBot.newRound(): overheat if botNumber is within 3 of a private
        # random target.  sleep is 1..5 ms per frame, PROCESSOR_LIMIT is 2 s.
        target = r.integers(0, N, size=(n, N))
        numbers = np.arange(N)[None, :]
        will_overheat = (numbers >= target - 3) & (numbers <= target + 3)
        sleep_ms = r.integers(1, 6, size=(n, N)).astype(np.float32)
        frames = C.PROCESSOR_LIMIT * 1000.0 / sleep_ms
        self.rb_cpu_left[idx] = np.where(will_overheat, frames, np.inf)

        self.dr_move[idx] = r.integers(0, 4, size=(n, N))
        self.dr_count[idx] = 50
        self.dr_last_x[idx] = -1.0
        self.dr_last_y[idx] = -1.0
        self.overheated[idx] = False

    # ------------------------------------------------------------------
    def act(self, arena, which: np.ndarray) -> np.ndarray:
        """Return ``(batch, bot)`` actions; ``which`` selects the behaviour."""
        rand_a = self._randbot(arena, which == RANDBOT)
        drone_a = self._drone(arena, which == DRONE)
        hunt_a = self._hunter(arena)
        out = np.where(which == DRONE, drone_a, rand_a)
        out = np.where(which == HUNTER, hunt_a, out)
        # An overheated bot is never asked for a move at all.
        return np.where(self.overheated, C.STAY, out)

    # ------------------------------------------------------------------
    def _randbot(self, arena, mine: np.ndarray) -> np.ndarray:
        live = mine & arena.alive
        self.rb_cpu_left = np.where(live, self.rb_cpu_left - 1.0, self.rb_cpu_left)
        self.overheated |= live & (self.rb_cpu_left <= 0.0)

        self.rb_count = np.where(live, self.rb_count + 1, self.rb_count)
        reroll = live & (self.rb_count >= 30)
        choice = self.rng.integers(0, 8, size=self.rb_move.shape)
        self.rb_move = np.where(reroll, choice, self.rb_move)
        self.rb_count = np.where(reroll, np.where(choice >= C.FIREUP, 99, 0),
                                 self.rb_count)
        return self.rb_move

    # ------------------------------------------------------------------
    def _drone(self, arena, mine: np.ndarray) -> np.ndarray:
        live = mine & arena.alive
        self.dr_count = np.where(live, self.dr_count - 1, self.dr_count)

        chatter = live & (self.rng.random(self.dr_count.shape) < 0.02)

        shot_ok = arena.shot_ok()
        fire = live & (self.dr_count % 25 == 0) & shot_ok
        stuck = (arena.x == self.dr_last_x) & (arena.y == self.dr_last_y)
        turn = live & ~fire & ((self.dr_count == 0) | stuck)

        # UP -> LEFT -> DOWN -> RIGHT -> UP
        nxt = np.select(
            [self.dr_move == C.UP, self.dr_move == C.LEFT,
             self.dr_move == C.DOWN, self.dr_move == C.RIGHT],
            [C.LEFT, C.DOWN, C.RIGHT, C.UP], default=C.UP)
        self.dr_move = np.where(turn, nxt, self.dr_move)
        new_count = 50 + self.rng.integers(0, 100, size=self.dr_count.shape)
        self.dr_count = np.where(turn, new_count, self.dr_count)

        self.dr_last_x = np.where(live, arena.x, self.dr_last_x)
        self.dr_last_y = np.where(live, arena.y, self.dr_last_y)

        firing = self.dr_move + C.FIREUP   # UP->FIREUP, ... RIGHT->FIRERIGHT
        action = np.where(fire, firing, self.dr_move)
        return np.where(chatter, C.STAY, action)

    # ------------------------------------------------------------------
    def _hunter(self, arena) -> np.ndarray:
        """Align on the nearest live opponent, shoot it, sidestep bullets."""
        B, N = self.B, self.N
        cx, cy = arena.centre()
        rel_x = cx[:, None, :] - cx[:, :, None]
        rel_y = cy[:, None, :] - cy[:, :, None]
        dist = np.sqrt(rel_x ** 2 + rel_y ** 2)
        valid = (~np.eye(N, dtype=bool)[None]) & arena.alive[:, None, :]
        dist_v = np.where(valid, dist, np.inf)
        tgt = np.argmin(dist_v, axis=2)[:, :, None]
        dx = np.take_along_axis(rel_x, tgt, 2)[:, :, 0]
        dy = np.take_along_axis(rel_y, tgt, 2)[:, :, 0]
        has_target = np.isfinite(np.take_along_axis(dist_v, tgt, 2)[:, :, 0])

        shot_ok = arena.shot_ok()
        aligned_h = (np.abs(dy) < C.RADIUS) & has_target & shot_ok
        aligned_v = (np.abs(dx) < C.RADIUS) & has_target & shot_ok
        shoot = np.where(aligned_h, np.where(dx > 0, C.FIRERIGHT, C.FIRELEFT),
                np.where(aligned_v, np.where(dy > 0, C.FIREDOWN, C.FIREUP), -1))

        # Close the smaller offset first: that is what puts you on a firing line.
        close_y = np.where(dy > 0, C.DOWN, C.UP)
        close_x = np.where(dx > 0, C.RIGHT, C.LEFT)
        approach = np.where(np.abs(dy) <= np.abs(dx), close_y, close_x)

        # Sidestep the most imminent incoming bullet.
        K = arena.K
        fbx = arena.bx.reshape(B, 1, N * K)
        fby = arena.by.reshape(B, 1, N * K)
        fvx = arena.bvx.reshape(B, 1, N * K)
        fvy = arena.bvy.reshape(B, 1, N * K)
        fact = arena.bactive.reshape(B, 1, N * K)
        horiz = fvx != 0.0
        perp = np.where(horiz, fby - cy[:, :, None], fbx - cx[:, :, None])
        along = np.where(horiz, (cx[:, :, None] - fbx) * np.sign(fvx),
                         (cy[:, :, None] - fby) * np.sign(fvy))
        danger = fact & (along > 0) & (along < 15 * C.BULLET_SPEED) & (np.abs(perp) < C.RADIUS)
        rank = np.where(danger, along, np.inf)
        b = np.argmin(rank, axis=2)[:, :, None]
        in_danger = danger.any(2)
        b_horiz = np.take_along_axis(np.broadcast_to(horiz, perp.shape), b, 2)[:, :, 0]
        b_perp = np.take_along_axis(perp, b, 2)[:, :, 0]
        # Bullet is above/left of me -> move away from it on the other axis.
        dodge = np.where(b_horiz, np.where(b_perp > 0, C.UP, C.DOWN),
                         np.where(b_perp > 0, C.LEFT, C.RIGHT))

        action = np.where(shoot >= 0, shoot, approach)
        action = np.where(in_danger, dodge, action)
        return np.where(has_target, action, C.STAY)
