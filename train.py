#!/usr/bin/env python3
"""Train the BattleBots policy with self-play PPO.

    python train.py --minutes 30 --out models/clanker.pt

The reward is the arena's own scoring function, scaled down for numerical
comfort: five points a kill, a tenth of a point per second alive, and the
whole round's survival points to the last bot standing.  Nothing else is
shaped in, because anything else is a guess about how to play, and the point
of the exercise is to find that out rather than assume it.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

from battlebots import constants as C
from battlebots.features import OBS_DIM
from battlebots.policy import ActorCritic
from battlebots.runner import MatchRunner

REWARD_SCALE = 0.2


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="models/clanker.pt", help="checkpoint path")
    p.add_argument("--resume", default=None, help="checkpoint to continue from")
    p.add_argument("--steps", type=int, default=200_000_000,
                   help="agent-step budget (stop whichever limit comes first)")
    p.add_argument("--minutes", type=float, default=None, help="wall-clock budget")
    p.add_argument("--batch", type=int, default=256, help="rounds simulated in parallel")
    p.add_argument("--rollout", type=int, default=96, help="frames per PPO iteration")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--minibatch", type=int, default=16384)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--final-lr-frac", type=float, default=0.1,
                   help="learning rate at the end of the budget, as a fraction of --lr")
    p.add_argument("--gamma", type=float, default=0.999)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--pool-size", type=int, default=6)
    p.add_argument("--pool-every", type=int, default=25,
                   help="iterations between adding a snapshot to the opponent pool")
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=os.cpu_count() or 4)
    return p.parse_args()


@torch.no_grad()
def evaluate(model, episodes: int = 64, seed: int = 12345, deterministic: bool = False):
    """One learner against a nine-bot field, scored the way the arena does.

    The field is the same mix the ``tournament`` scenario draws -- mostly
    RandBots and Drones with some hunters mixed in -- so it is harder than the
    all-RandBot field the real arena builds.  ``evaluate.py`` breaks the
    results down by field; this is just a training-time pulse.
    """
    runner = MatchRunner(batch=episodes, seed=seed,
                         mode_probs=(1.0, 0.0, 0.0), use_pool=False)
    scores, kills, wins, survived = [], [], [], []
    done_rounds = 0
    for _ in range(C.MAX_STEPS):
        if done_rounds >= episodes:
            break
        obs = torch.from_numpy(runner.observations().reshape(-1, OBS_DIM))
        act, _, _ = model.act(obs, deterministic=deterministic)
        act = act.numpy().reshape(runner.B, runner.N)
        _, _, over, stats = runner.step(act)
        if stats:
            scores.append(stats["score"])
            kills.append(stats["kills"])
            survived.append(stats["survived"])
            if "win_rate" in stats:
                wins.append(stats["win_rate"])
            done_rounds += stats["rounds"]
    return {
        "score": float(np.mean(scores)),
        "kills": float(np.mean(kills)),
        "survival_rate": float(np.mean(survived)),
        "win_rate": float(np.mean(wins)) if wins else float("nan"),
    }


def main():
    args = parse_args()
    torch.set_num_threads(max(1, args.threads))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    model = ActorCritic()
    start_iter = 0
    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        start_iter = ckpt.get("iteration", 0)
        print(f"resumed from {args.resume} at iteration {start_iter}")

    opt = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)
    runner = MatchRunner(batch=args.batch, seed=args.seed)
    pool: list[dict] = []
    pool_model = ActorCritic()

    T, B, N = args.rollout, args.batch, runner.N
    obs_buf = np.zeros((T, B, N, OBS_DIM), np.float32)
    act_buf = np.zeros((T, B, N), np.int64)
    logp_buf = np.zeros((T, B, N), np.float32)
    val_buf = np.zeros((T + 1, B, N), np.float32)
    rew_buf = np.zeros((T, B, N), np.float32)
    done_buf = np.zeros((T, B, N), np.float32)
    valid_buf = np.zeros((T, B, N), bool)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    history = []
    total_steps = 0
    t_start = time.time()
    iteration = start_iter

    while total_steps < args.steps:
        elapsed_min = (time.time() - t_start) / 60.0
        if args.minutes is not None and elapsed_min >= args.minutes:
            break
        iteration += 1

        # Anneal against whichever budget is binding.
        progress = total_steps / args.steps
        if args.minutes:
            progress = max(progress, elapsed_min / args.minutes)
        lr = args.lr * (1.0 - (1.0 - args.final_lr_frac) * min(progress, 1.0))
        for group in opt.param_groups:
            group["lr"] = lr

        use_pool = bool(pool)
        if use_pool:
            pool_model.load_state_dict(pool[np.random.randint(len(pool))])

        ep_stats = []
        for t in range(T):
            obs = runner.observations()
            flat = torch.from_numpy(obs.reshape(-1, OBS_DIM))
            with torch.no_grad():
                action, logp, value = model.act(flat)
            action = action.numpy().reshape(B, N)
            pool_action = None
            if use_pool and runner.pool_mask().any():
                with torch.no_grad():
                    pa, _, _ = pool_model.act(flat, deterministic=False)
                pool_action = pa.numpy().reshape(B, N)

            valid = runner.learner_mask()
            obs_buf[t] = obs
            act_buf[t] = action
            logp_buf[t] = logp.numpy().reshape(B, N)
            val_buf[t] = value.numpy().reshape(B, N)
            valid_buf[t] = valid

            reward, agent_done, over, stats = runner.step(action, pool_action)
            rew_buf[t] = reward * REWARD_SCALE
            # Invalid steps get done=1 so the GAE recursion never carries an
            # advantage across a slot that changed hands between rounds.
            done_buf[t] = np.maximum(agent_done, ~valid).astype(np.float32)
            total_steps += int(valid.sum())
            if stats:
                ep_stats.append(stats)

        with torch.no_grad():
            last_obs = torch.from_numpy(runner.observations().reshape(-1, OBS_DIM))
            val_buf[T] = model.critic(last_obs).squeeze(-1).numpy().reshape(B, N)

        # --- GAE ------------------------------------------------------
        adv = np.zeros((T, B, N), np.float32)
        gae = np.zeros((B, N), np.float32)
        for t in reversed(range(T)):
            nonterminal = 1.0 - done_buf[t]
            delta = rew_buf[t] + args.gamma * val_buf[t + 1] * nonterminal - val_buf[t]
            gae = delta + args.gamma * args.gae_lambda * nonterminal * gae
            adv[t] = gae
        ret = adv + val_buf[:T]

        sel = valid_buf.reshape(-1)
        if sel.sum() < 1024:
            continue
        b_obs = torch.from_numpy(obs_buf.reshape(-1, OBS_DIM)[sel])
        b_act = torch.from_numpy(act_buf.reshape(-1)[sel])
        b_logp = torch.from_numpy(logp_buf.reshape(-1)[sel])
        b_adv = torch.from_numpy(adv.reshape(-1)[sel])
        b_ret = torch.from_numpy(ret.reshape(-1)[sel])
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

        n = b_obs.shape[0]
        idx = np.arange(n)
        losses = []
        for _ in range(args.epochs):
            np.random.shuffle(idx)
            for start in range(0, n, args.minibatch):
                mb = torch.from_numpy(idx[start:start + args.minibatch])
                logp, entropy, value = model.evaluate(b_obs[mb], b_act[mb])
                ratio = (logp - b_logp[mb]).exp()
                a = b_adv[mb]
                pg = -torch.min(ratio * a,
                                torch.clamp(ratio, 1 - args.clip, 1 + args.clip) * a).mean()
                vf = nn.functional.mse_loss(value, b_ret[mb])
                ent = entropy.mean()
                loss = pg + args.vf_coef * vf - args.ent_coef * ent
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                opt.step()
                losses.append((pg.item(), vf.item(), ent.item()))

        if iteration % args.pool_every == 0:
            pool.append(copy.deepcopy(model.state_dict()))
            if len(pool) > args.pool_size:
                pool.pop(0)

        pg, vf, ent = np.mean(losses, axis=0)
        elapsed = time.time() - t_start
        line = (f"it {iteration:5d} | steps {total_steps/1e6:6.2f}M | "
                f"{total_steps/max(elapsed,1e-9):7.0f}/s | lr {lr:.1e} | "
                f"pg {pg:+.4f} vf {vf:.4f} ent {ent:.3f}")
        if ep_stats:
            line += (f" | train score {np.mean([s['score'] for s in ep_stats]):5.2f}"
                     f" kills {np.mean([s['kills'] for s in ep_stats]):4.2f}")
        print(line, flush=True)

        if iteration % args.eval_every == 0:
            ev = evaluate(model, deterministic=False)
            greedy = evaluate(model, deterministic=True)
            history.append({"iteration": iteration, "steps": total_steps,
                            "sampled": ev, "greedy": greedy})
            print(f"    eval, one bot vs a mixed stock field:"
                  f"  sampled score {ev['score']:5.2f} win {ev['win_rate']:.2f}"
                  f"  |  greedy score {greedy['score']:5.2f} "
                  f"win {greedy['win_rate']:.2f}", flush=True)
            torch.save({"model": model.state_dict(), "iteration": iteration,
                        "steps": total_steps, "obs_dim": OBS_DIM,
                        "history": history}, args.out)

    ev = evaluate(model, episodes=128, deterministic=False)
    history.append({"iteration": iteration, "steps": total_steps, "sampled": ev})
    torch.save({"model": model.state_dict(), "iteration": iteration,
                "steps": total_steps, "obs_dim": OBS_DIM,
                "history": history}, args.out)
    print(f"\nsaved {args.out}")
    print("final eval: " + json.dumps(ev, indent=2))


if __name__ == "__main__":
    main()
