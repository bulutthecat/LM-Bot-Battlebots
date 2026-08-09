#!/usr/bin/env python3
"""Watch a trained bot play a round, in the terminal.

    python watch.py --checkpoint models/clanker.pt

The old version of this project needed pygame for this.  A round is a handful
of circles on a 1000x700 field, so a character grid says everything useful and
costs no dependency at all.  Use ``--trace`` instead if you want a text log of
what the bot did rather than an animation.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time

import numpy as np
import torch

from battlebots import constants as C
from battlebots import opponents as O
from battlebots.features import OBS_DIM
from battlebots.policy import ActorCritic
from battlebots.runner import MatchRunner, LEARNER

SUBJECT = "\033[96m@\033[0m"      # the bot under test
ENEMY = "\033[93mo\033[0m"
CORPSE = "\033[90m+\033[0m"
SHOT_H = "\033[91m-\033[0m"
SHOT_V = "\033[91m|\033[0m"

FIELDS = {
    "rand": [O.RANDBOT] * 9,
    "drone": [O.DRONE] * 9,
    "hunter": [O.HUNTER] * 9,
    "mixed": [O.RANDBOT] * 5 + [O.DRONE] * 2 + [O.HUNTER] * 2,
}


def render(arena, seat, cols, rows):
    grid = [[" "] * cols for _ in range(rows)]

    def put(x, y, ch):
        c = int(x / C.RIGHT_EDGE * (cols - 1))
        r = int((y - C.TOP_EDGE) / (C.BOTTOM_EDGE - C.TOP_EDGE) * (rows - 1))
        if 0 <= r < rows and 0 <= c < cols:
            grid[r][c] = ch

    for i in range(arena.N):
        for k in range(arena.K):
            if arena.bactive[0, i, k]:
                put(arena.bx[0, i, k], arena.by[0, i, k],
                    SHOT_H if arena.bvx[0, i, k] != 0 else SHOT_V)
    for i in range(arena.N):
        if i == seat:
            continue
        put(arena.x[0, i] + C.RADIUS, arena.y[0, i] + C.RADIUS,
            CORPSE if arena.dead[0, i] else ENEMY)
    if not arena.dead[0, seat]:
        put(arena.x[0, seat] + C.RADIUS, arena.y[0, seat] + C.RADIUS, SUBJECT)

    top = "+" + "-" * cols + "+"
    return "\n".join([top] + ["|" + "".join(r) + "|" for r in grid] + [top])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default="models/clanker.pt")
    ap.add_argument("--field", choices=sorted(FIELDS), default="rand")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--fps", type=float, default=20.0)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--trace", action="store_true",
                    help="print a text log of the bot's actions instead of animating")
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = ActorCritic()
    model.load_state_dict(ckpt["model"])
    model.eval()

    seed = args.seed if args.seed is not None else int(time.time())
    runner = MatchRunner(batch=1, seed=seed, use_pool=False)
    kinds = np.array(FIELDS[args.field], np.int64) + 2
    seat = 0

    def rig(mask):
        if not mask.any():
            return
        ctrl = np.insert(runner.rng.permutation(kinds), seat, LEARNER)
        runner.ctrl[0] = ctrl
        runner.script_kind[0] = np.clip(ctrl - 2, 0, None)

    runner._assign = rig
    rig(np.ones(1, bool))

    term = shutil.get_terminal_size((100, 30))
    cols = max(40, min(term.columns - 4, 118))
    rows = max(12, min(term.lines - 8, 34))

    for _ in range(args.rounds):
        frame = 0
        while True:
            obs = torch.from_numpy(runner.observations().reshape(-1, OBS_DIM))
            with torch.no_grad():
                act, _, _ = model.act(obs, deterministic=True)
            act = act.numpy().reshape(1, runner.N)
            action = int(act[0, seat])
            a = runner.arena
            alive_before = not a.dead[0, seat]

            if args.trace:
                if frame % 10 == 0 and alive_before:
                    print(f"{frame:5d}  {C.ACTION_NAMES[action]:9s} "
                          f"at ({a.x[0, seat]:6.1f},{a.y[0, seat]:6.1f})  "
                          f"alive {int(a.alive[0].sum())}  kills {a.kills[0, seat]}")
            else:
                sys.stdout.write("\033[H\033[J")
                sys.stdout.write(render(a, seat, cols, rows) + "\n")
                sys.stdout.write(
                    f" frame {frame:4d}/{a.max_steps}   alive {int(a.alive[0].sum()):2d}"
                    f"   kills {a.kills[0, seat]}   score {a.score[0, seat]:5.2f}"
                    f"   action {C.ACTION_NAMES[action]:9s}"
                    f"   {'DEAD' if not alive_before else '    '}\n")
                sys.stdout.flush()
                time.sleep(1.0 / args.fps)

            _, _, over, _ = runner.step(act)
            frame += 1
            if over[0]:
                break
        print(f"round over after {frame} frames "
              f"({frame / C.FRAMES_PER_SEC:.1f}s of arena time)")


if __name__ == "__main__":
    main()
