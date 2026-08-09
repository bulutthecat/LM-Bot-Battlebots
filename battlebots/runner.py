"""Glue between the arena, the feature encoder and whoever is driving each slot.

Every round in the batch independently draws a *scenario* that decides who
controls each of the ten slots:

``tournament``  one learner against nine stock arena bots -- this is what the
                real ``fullReset()`` builds, so it is what the bot is graded on
``selfplay``    all ten slots are the current policy
``league``      a mix of the current policy, frozen snapshots of older
                policies, and stock bots

Training only on the tournament scenario produces a bot that beats RandBots
and loses to anything that aims; training only on self-play produces a bot
tuned for opponents nothing like the ones it will actually meet.  The mix
covers both.
"""

from __future__ import annotations

import numpy as np

from . import constants as C
from . import features as F
from . import opponents as O
from .arena import BatchedArena

LEARNER, POOL, S_RAND, S_DRONE, S_HUNTER = 0, 1, 2, 3, 4

MODE_TOURNAMENT, MODE_SELFPLAY, MODE_LEAGUE = 0, 1, 2


class MatchRunner:
    def __init__(self, batch: int, num_bots: int = C.NUM_BOTS,
                 max_steps: int = C.MAX_STEPS, seed: int | None = None,
                 mode_probs=(0.35, 0.35, 0.30), use_pool: bool = True):
        self.rng = np.random.default_rng(seed)
        self.B, self.N = batch, num_bots
        self.arena = BatchedArena(batch, num_bots, max_steps, rng=self.rng)
        self.memory = F.Memory(batch, num_bots)
        self.scripts = O.ScriptedBots(batch, num_bots, self.rng)
        self.mode_probs = np.array(mode_probs, np.float64)
        self.mode_probs /= self.mode_probs.sum()
        self.use_pool = use_pool

        self.ctrl = np.zeros((batch, num_bots), np.int64)
        self.script_kind = np.zeros((batch, num_bots), np.int64)
        self._assign(np.ones(batch, bool))

    # ------------------------------------------------------------------
    def _assign(self, mask: np.ndarray) -> None:
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            return
        n, N = idx.size, self.N
        r = self.rng
        modes = r.choice(3, size=n, p=self.mode_probs)
        if not self.use_pool:
            modes = np.where(modes == MODE_LEAGUE, MODE_TOURNAMENT, modes)

        # Tournament: exactly one learner against a nine-bot field.  The real
        # arena fills every empty slot with a RandBot, but a field of nothing
        # but RandBots teaches you nothing about opponents that aim, so the
        # mix is deliberately weighted towards aggression: roughly 40% RandBot
        # and 30% each Drone and hunter, with the RandBot share resampled per
        # round.  The all-RandBot case is what evaluate.py reports separately.
        mix = r.random((n, 1))
        stock = np.where(r.random((n, N)) < 0.15 + 0.5 * mix, S_RAND,
                 np.where(r.random((n, N)) < 0.5, S_DRONE, S_HUNTER))
        tour = stock.copy()
        tour[np.arange(n), r.integers(0, N, n)] = LEARNER

        league = r.choice([LEARNER, POOL, S_RAND, S_DRONE, S_HUNTER], size=(n, N),
                          p=[0.40, 0.28, 0.15, 0.05, 0.12])
        league[np.arange(n), r.integers(0, N, n)] = LEARNER

        selfplay = np.full((n, N), LEARNER, np.int64)

        ctrl = np.where(modes[:, None] == MODE_TOURNAMENT, tour,
               np.where(modes[:, None] == MODE_SELFPLAY, selfplay, league))

        self.ctrl[idx] = ctrl
        self.script_kind[idx] = np.clip(ctrl - S_RAND, 0, None)

    def _reset_rounds(self, mask: np.ndarray) -> None:
        self.arena.reset(mask)
        self.memory.reset(mask)
        self.scripts.reset(mask)
        self._assign(mask)

    # ------------------------------------------------------------------
    def observations(self) -> np.ndarray:
        a = self.arena
        return F.build_observations(
            a.x, a.y, a.dead, a.last_move.astype(np.int64),
            a.bx, a.by, a.bvx, a.bvy, a.bactive,
            a.shot_ok(), self.memory.prev_action, self.memory.frames_since_shot)

    def learner_mask(self) -> np.ndarray:
        return (self.ctrl == LEARNER) & self.arena.alive

    def pool_mask(self) -> np.ndarray:
        return (self.ctrl == POOL) & self.arena.alive

    # ------------------------------------------------------------------
    def step(self, learner_actions: np.ndarray, pool_actions: np.ndarray | None = None):
        """Advance one frame.

        Returns ``(reward, agent_done, round_over, finished_stats)`` where
        ``agent_done`` is per bot and ``finished_stats`` describes rounds that
        ended on this frame (used for logging).
        """
        scripted = self.scripts.act(self.arena, self.script_kind)
        actions = np.where(self.ctrl == LEARNER, learner_actions, scripted)
        if pool_actions is not None:
            actions = np.where(self.ctrl == POOL, pool_actions, actions)

        self.memory.update(actions)
        reward, died, over = self.arena.step(actions)

        agent_done = died | over[:, None]
        stats = self._collect_stats(over)
        if over.any():
            self._reset_rounds(over)
        return reward, agent_done, over, stats

    def _collect_stats(self, over: np.ndarray) -> dict:
        if not over.any():
            return {}
        rows = np.flatnonzero(over)
        learner = self.ctrl[rows] == LEARNER
        if not learner.any():
            return {}
        alive = self.arena.alive[rows]
        kills = self.arena.kills[rows]
        score = self.arena.score[rows]
        stats = {
            "score": float(score[learner].mean()),
            "kills": float(kills[learner].mean()),
            "survived": float(alive[learner].mean()),
            "rounds": int(rows.size),
        }
        # "Won" means top score in the round, which is how the arena ranks bots.
        best = score.max(1, keepdims=True)
        won = (score >= best - 1e-6) & learner
        solo = learner.sum(1) == 1
        if solo.any():
            stats["win_rate"] = float(won[solo].any(1).mean())
        return stats
