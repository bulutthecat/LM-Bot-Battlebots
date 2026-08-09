#!/usr/bin/env python3
"""Bake a trained policy into a single self-contained ``ClankerBot.java``.

    python export_java.py --checkpoint models/clanker.pt

The arena gives each bot ``PROCESSOR_LIMIT`` = 2 seconds of CPU for a whole
90 second round and disables anyone who goes over.  That is why the policy is
compiled into the bot instead of being served over HTTP: at 2700 frames a
round the budget is about 740 microseconds per frame, and a single loopback
request does not fit in that, never mind 2700 of them.  Embedding the weights
also keeps the bot inside the arena's "one class, one file, no threads" rule.

Weights are stored as base64 of little-endian 16-bit fixed point with one
scale per tensor.  Round-trip error is ~1e-5 per weight; the exporter checks
that the quantised network still picks the same action as the float one on a
large sample of real game states before it writes anything.
"""

from __future__ import annotations

import argparse
import base64
import datetime
import os

import numpy as np
import torch

from battlebots import constants as C
from battlebots import features as F
from battlebots.policy import ActorCritic, NumpyActor
from battlebots.runner import MatchRunner

TEMPLATE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "tools", "ClankerBot.java.tmpl")
DEFAULT_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "BattlebotsStarterKit-main", "bots", "ClankerBot.java")
CHUNK = 20000        # a Java string literal is capped at 64KB


def quantise(tensor: np.ndarray) -> tuple[np.ndarray, float]:
    """Symmetric 16-bit fixed point.  Returns the codes and their scale."""
    peak = float(np.abs(tensor).max())
    scale = peak / 32767.0 if peak > 0 else 1.0
    codes = np.clip(np.rint(tensor / scale), -32767, 32767).astype("<i2")
    return codes, scale


def collect_states(n_frames: int = 400, batch: int = 32, seed: int = 7) -> np.ndarray:
    """Observations from real rounds, for verifying the quantised network."""
    runner = MatchRunner(batch=batch, seed=seed)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_frames):
        obs = runner.observations()
        out.append(obs.reshape(-1, F.OBS_DIM))
        runner.step(rng.integers(0, C.NUM_ACTIONS, size=(runner.B, runner.N)))
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default="models/clanker.pt")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--weights-npz", default="models/clanker_int16.npz",
                    help="dequantised weights, used by the Java parity check")
    ap.add_argument("--max-disagreement", type=float, default=0.005,
                    help="tolerated fraction of states where quantisation flips the action")
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = ActorCritic()
    model.load_state_dict(ckpt["model"])
    model.eval()

    layers = model.actor_weights()
    (w1, b1), (w2, b2), (w3, b3) = layers
    obs_dim, h1 = w1.shape
    h2 = w2.shape[1]
    na = w3.shape[1]
    assert obs_dim == F.OBS_DIM and na == C.NUM_ACTIONS

    tensors = [w1, b1, w2, b2, w3, b3]
    blobs, scales = [], []
    for t in tensors:
        codes, scale = quantise(t)
        blobs.append(codes.reshape(-1).tobytes())
        scales.append(scale)
    packed = base64.b64encode(b"".join(blobs)).decode("ascii")

    # --- does quantisation change how it plays? ------------------------
    deq = [np.asarray(np.frombuffer(b, "<i2"), np.float32).reshape(t.shape) * s
           for b, s, t in zip(blobs, scales, tensors)]
    exact = NumpyActor([(w1, b1), (w2, b2), (w3, b3)])
    approx = NumpyActor([(deq[0], deq[1]), (deq[2], deq[3]), (deq[4], deq[5])])
    states = collect_states()
    disagree = float((exact.logits(states).argmax(1) != approx.logits(states).argmax(1)).mean())
    print(f"quantisation check: {len(states):,} states, "
          f"{disagree * 100:.3f}% action changes")
    if disagree > args.max_disagreement:
        raise SystemExit(f"quantisation changes {disagree:.1%} of actions, "
                         f"above the {args.max_disagreement:.1%} limit")

    os.makedirs(os.path.dirname(args.weights_npz) or ".", exist_ok=True)
    np.savez(args.weights_npz, w1=deq[0], b1=deq[1], w2=deq[2], b2=deq[3],
             w3=deq[4], b3=deq[5])

    # --- render the Java ------------------------------------------------
    chunks = [packed[i:i + CHUNK] for i in range(0, len(packed), CHUNK)]
    packed_java = ",\n".join(f'        "{c}"' for c in chunks)
    macs = obs_dim * h1 + h1 * h2 + h2 * na

    history = ckpt.get("history") or []
    steps = ckpt.get("steps") or (history[-1].get("steps") if history else 0)
    training = (f"{steps / 1e6:.0f} million frames" if steps >= 1e6
                else f"{steps:,} frames")

    subs = {
        "ARCH": f"{obs_dim}-{h1}-{h2}-{na}",
        "MACS": f"{macs // 1000}k",
        "TRAINING": training,
        "VERSION": datetime.date.today().isoformat(),
        "OBS_DIM": obs_dim, "H1": h1, "H2": h2, "NA": na,
        "PACKED": packed_java,
        "SCALES": ", ".join(repr(float(s)) for s in scales),
        "POS_SCALE_X": F.POS_SCALE_X, "POS_SCALE_Y": F.POS_SCALE_Y,
        "ROOM_SCALE": F.ROOM_SCALE, "REL_SCALE": F.REL_SCALE,
        "DIST_SCALE": F.DIST_SCALE, "BULLET_REL_SCALE": F.BULLET_REL_SCALE,
        "THREAT_HORIZON": F.THREAT_HORIZON, "ESCAPE_HORIZON": F.ESCAPE_HORIZON,
        "ESCAPE_LOOKAHEAD": F.ESCAPE_LOOKAHEAD,
        "THREAT_WIDTH": F.THREAT_WIDTH, "SHOT_CLOCK": F.SHOT_CLOCK,
        "NUM_OPPONENT_SLOTS": F.NUM_OPPONENT_SLOTS,
        "NUM_TOMB_SLOTS": F.NUM_TOMB_SLOTS,
        "NUM_THREAT_SLOTS": F.NUM_THREAT_SLOTS,
        "FIELD_SIZE": float(C.NUM_BOTS - 1),
        "OFF_PREV_ACTION": F.OFF_PREV_ACTION, "OFF_DIR_THREAT": F.OFF_DIR_THREAT,
        "OFF_THREATS": F.OFF_THREATS, "OFF_ESCAPE": F.OFF_ESCAPE,
        "OFF_OPPONENTS": F.OFF_OPPONENTS, "OFF_FIRELINES": F.OFF_FIRELINES,
        "OFF_TOMBS": F.OFF_TOMBS,
    }

    with open(TEMPLATE) as fh:
        src = fh.read()
    for key, value in subs.items():
        src = src.replace(f"@@{key}@@", str(value))
    if "@@" in src:
        raise SystemExit("template still has unfilled placeholders")

    with open(args.out, "w") as fh:
        fh.write(src)
    print(f"wrote {args.out} ({os.path.getsize(args.out) / 1024:.0f} KB, "
          f"{sum(t.size for t in tensors):,} weights)")


if __name__ == "__main__":
    main()
