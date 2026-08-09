#!/usr/bin/env python3
"""Prove the exported Java bot plays exactly like the trained Python policy.

    python tools/parity_check.py

Captures real game states from the simulator, writes down exactly what the
arena would hand ``Bot.getMove()`` for one bot in each state, and records the
observation vector and action the Python side computes.  Then compiles the
starter kit together with ``tools/java/ParityHarness.java`` and replays the
same states through the exported ``ClankerBot``.

A port of a 101-feature encoder from numpy to Java is exactly the kind of
thing that ends up 95% right and quietly loses matches, so this is checked
feature by feature, not just on the final action.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from battlebots import constants as C          # noqa: E402
from battlebots import features as F           # noqa: E402
from battlebots.policy import NumpyActor       # noqa: E402
from battlebots.runner import MatchRunner      # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KIT = os.path.join(ROOT, "BattlebotsStarterKit-main")


def capture(actor, cases: int, batch: int, seed: int):
    """Roll out real rounds and snapshot one bot's view per game per frame."""
    runner = MatchRunner(batch=batch, seed=seed)
    rng = np.random.default_rng(seed + 1)
    rows = []
    while len(rows) < cases:
        obs = runner.observations()
        a = runner.arena
        logits = actor.logits(obs.reshape(-1, F.OBS_DIM))
        actions = logits.argmax(1).reshape(batch, a.N)

        for b in range(batch):
            alive = np.flatnonzero(~a.dead[b])
            if alive.size == 0:
                continue
            i = int(rng.choice(alive))
            live = [j for j in range(a.N) if j != i and not a.dead[b, j]]
            dead = [j for j in range(a.N) if j != i and a.dead[b, j]]
            bullets = []
            for owner in range(a.N):
                for slot in range(a.K):
                    if a.bactive[b, owner, slot]:
                        bullets.append((a.bx[b, owner, slot], a.by[b, owner, slot],
                                        a.bvx[b, owner, slot], a.bvy[b, owner, slot]))
            rows.append({
                "me": (float(a.x[b, i]), float(a.y[b, i])),
                "shot_ok": bool(a.shot_ok()[b, i]),
                "prev_action": int(runner.memory.prev_action[b, i]),
                "frames_since_shot": float(runner.memory.frames_since_shot[b, i]),
                # last_move is an action index here; the arena's constant is +1
                "live": [(float(a.x[b, j]), float(a.y[b, j]),
                          int(a.last_move[b, j]) + 1) for j in live],
                "dead": [(float(a.x[b, j]), float(a.y[b, j])) for j in dead],
                "bullets": bullets,
                "obs": obs[b, i].astype(np.float64),
                "logits": logits[b * a.N + i].astype(np.float64),
                "best": int(actions[b, i]),
            })
            if len(rows) >= cases:
                break

        # Explore off-policy too, so the fixture covers states a greedy policy
        # would never reach.
        noisy = rng.random(actions.shape) < 0.25
        actions = np.where(noisy, rng.integers(0, C.NUM_ACTIONS, actions.shape), actions)
        runner.step(actions)
    return rows


def write_fixture(rows, path: str) -> None:
    with open(path, "w") as fh:
        fh.write(f"{len(rows)}\n{F.OBS_DIM}\n")
        for r in rows:
            fh.write(f"{r['me'][0]!r} {r['me'][1]!r} {int(r['shot_ok'])} "
                     f"{r['prev_action']} {r['frames_since_shot']!r} {r['best']}\n")
            fh.write(str(len(r["live"])))
            for x, y, lm in r["live"]:
                fh.write(f" {x!r} {y!r} {lm}")
            fh.write("\n")
            fh.write(str(len(r["dead"])))
            for x, y in r["dead"]:
                fh.write(f" {x!r} {y!r}")
            fh.write("\n")
            fh.write(str(len(r["bullets"])))
            for x, y, vx, vy in r["bullets"]:
                fh.write(f" {float(x)!r} {float(y)!r} {float(vx)!r} {float(vy)!r}")
            fh.write("\n")
            fh.write(" ".join(repr(float(v)) for v in r["obs"]))
            fh.write("\n")
            fh.write(str(len(r["logits"])) + " ")
            fh.write(" ".join(repr(float(v)) for v in r["logits"]))
            fh.write("\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default="models/clanker_int16.npz",
                    help="dequantised weights written by export_java.py")
    ap.add_argument("--cases", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--keep", action="store_true", help="keep the scratch build dir")
    args = ap.parse_args()

    w = np.load(os.path.join(ROOT, args.weights))
    actor = NumpyActor([(w["w1"], w["b1"]), (w["w2"], w["b2"]), (w["w3"], w["b3"])])

    print(f"capturing {args.cases} states...")
    rows = capture(actor, args.cases, args.batch, args.seed)

    work = tempfile.mkdtemp(prefix="battlebots-parity-")
    try:
        fixture = os.path.join(work, "states.txt")
        write_fixture(rows, fixture)
        print(f"fixture: {os.path.getsize(fixture) / 1e6:.1f} MB")

        classes = os.path.join(work, "classes")
        os.makedirs(classes)
        sources = [
            os.path.join(KIT, "arena", "BattleBotArena.java"),
            os.path.join(KIT, "arena", "BotInfo.java"),
            os.path.join(KIT, "arena", "Bullet.java"),
            os.path.join(KIT, "bots", "Bot.java"),
            os.path.join(KIT, "bots", "ClankerBot.java"),
            os.path.join(KIT, "bots", "RandBot.java"),
            os.path.join(KIT, "bots", "Drone.java"),
            os.path.join(KIT, "bots", "HumanBot.java"),
            os.path.join(KIT, "bots", "BotHelper.java"),
            os.path.join(ROOT, "tools", "java", "arena", "TestState.java"),
            os.path.join(ROOT, "tools", "java", "ParityHarness.java"),
        ]
        print("compiling...")
        r = subprocess.run(["javac", "-nowarn", "-d", classes] + sources,
                           capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout)
            print(r.stderr)
            raise SystemExit("javac failed")

        print("replaying through the Java bot...")
        r = subprocess.run(["java", "-cp", classes, "ParityHarness", fixture],
                           capture_output=True, text=True)
        print(r.stdout.strip())
        if r.stderr.strip():
            print(r.stderr.strip())
        ok = "PASS" in r.stdout
    finally:
        if args.keep:
            print(f"build dir kept at {work}")
        else:
            shutil.rmtree(work, ignore_errors=True)

    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
