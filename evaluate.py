#!/usr/bin/env python3
"""Score a trained policy the way the arena would.

    python evaluate.py --checkpoint models/clanker.pt

Every match is one bot under test against nine others, run to the arena's
90 second limit, scored with the arena's own rule (5 a kill, 0.1 a second
alive, the whole round's survival points to the last one standing).  For
reference the same fields are run with a hand-written aggressive bot in the
hot seat instead, so the numbers mean something.
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from battlebots import constants as C
from battlebots import opponents as O
from battlebots.features import OBS_DIM
from battlebots.policy import ActorCritic
from battlebots.runner import MatchRunner, LEARNER

FIELDS = {
    "9 RandBots (what the arena fills slots with)": [O.RANDBOT] * 9,
    "9 Drones": [O.DRONE] * 9,
    "9 aggressive hunters": [O.HUNTER] * 9,
    "mixed field (5 rand, 2 drone, 2 hunter)": [O.RANDBOT] * 5 + [O.DRONE] * 2 + [O.HUNTER] * 2,
}


class ScriptedSubject:
    """Baseline occupant of the hot seat: the hand-written hunter."""

    name = "hunter (hand-written baseline)"

    def actions(self, runner):
        return runner.scripts._hunter(runner.arena)


class RandomSubject:
    """Floor to measure against: uniformly random legal moves."""

    name = "random moves (floor)"

    def actions(self, runner):
        return runner.rng.integers(0, C.NUM_ACTIONS, (runner.B, runner.N))


class PolicySubject:
    def __init__(self, model, deterministic=False):
        self.model = model
        self.deterministic = deterministic
        self.name = "policy (greedy)" if deterministic else "policy (sampled, as shipped)"

    def actions(self, runner):
        obs = torch.from_numpy(runner.observations().reshape(-1, OBS_DIM))
        with torch.no_grad():
            act, _, _ = self.model.act(obs, deterministic=self.deterministic)
        return act.numpy().reshape(runner.B, runner.N)


def run_field(subject, script_kinds, rounds=200, seed=99):
    """Play ``rounds`` matches of one subject against a fixed field."""
    batch = min(rounds, 128)
    runner = MatchRunner(batch=batch, seed=seed, use_pool=False)
    n = runner.N

    kinds = np.array(script_kinds, np.int64) + O_OFFSET

    def rig(mask):
        """Seat the subject at a random index and shuffle the field around it."""
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            return
        ctrl = np.empty((idx.size, n), np.int64)
        for row in range(idx.size):
            seat = int(runner.rng.integers(0, n))
            ctrl[row] = np.insert(runner.rng.permutation(kinds), seat, LEARNER)
        runner.ctrl[idx] = ctrl
        runner.script_kind[idx] = np.clip(ctrl - O_OFFSET, 0, None)

    runner._assign = rig            # take over slot assignment
    rig(np.ones(batch, bool))

    scores, kills, survived, wins = [], [], [], []
    for _ in range(C.MAX_STEPS * 2):
        if len(scores) >= rounds:
            break
        act = subject.actions(runner)
        _, _, over, stats = runner.step(act)
        if stats:
            scores += [stats["score"]] * stats["rounds"]
            kills += [stats["kills"]] * stats["rounds"]
            survived += [stats["survived"]] * stats["rounds"]
            wins += [stats.get("win_rate", np.nan)] * stats["rounds"]
    return {
        "rounds": len(scores),
        "score": float(np.mean(scores)),
        "score_sd": float(np.std(scores)),
        "kills": float(np.mean(kills)),
        "survival": float(np.mean(survived)),
        "win": float(np.nanmean(wins)),
    }


O_OFFSET = 2   # runner control codes: S_RAND == 2 == RANDBOT + 2


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default="models/clanker.pt")
    ap.add_argument("--rounds", type=int, default=200)
    ap.add_argument("--skip-baselines", action="store_true")
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = ActorCritic()
    model.load_state_dict(ckpt["model"])
    model.eval()

    subjects = [PolicySubject(model, deterministic=False)]
    if not args.skip_baselines:
        subjects += [PolicySubject(model, deterministic=True),
                     ScriptedSubject(), RandomSubject()]

    header = (f"{'field':46s} {'subject':30s} {'score':>7s} {'kills':>6s} "
              f"{'alive':>6s} {'win':>6s}")
    print(header)
    print("-" * len(header))
    for field_name, kinds in FIELDS.items():
        for subject in subjects:
            r = run_field(subject, kinds, rounds=args.rounds)
            print(f"{field_name:46s} {subject.name:30s} "
                  f"{r['score']:7.2f} {r['kills']:6.2f} {r['survival']:6.2f} {r['win']:6.2f}")
        print()
    print("score = arena points, averaged over rounds; alive = fraction of rounds")
    print("survived to the end; win = fraction finished top of the scoreboard,")
    print("where chance is 0.10.")


if __name__ == "__main__":
    main()
