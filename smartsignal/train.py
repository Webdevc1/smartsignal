"""Train the shared traffic-light policy with Double DQN.

    python -m smartsignal.train --episodes 120 --out models/smartsignal.npz
    python -m smartsignal.train --neighbours --out models/smartsignal_nb.npz

Every episode uses freshly randomised demand (pattern, volumes, seed) so the policy learns to
handle traffic in general, not one rush hour. Every few episodes the greedy policy is scored on
fixed VALIDATION runs, and the best-scoring weights are kept; test runs (evaluate.py) use
different seeds that training never sees.
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

from . import demand as D
from .controllers import Actuated, run
from .dqn import DQNAgent, RLPolicy
from .env import CityEnv
from .sim import SimConfig

VALIDATION = [("uniform", 101), ("arterial", 102), ("surge", 103), ("random", 104)]


def validate(agent, cfg, neighbours, horizon=1800):
    scores = [run(cfg, D.make(name, seed=s), RLPolicy(agent, neighbours, interval=2), seed=s, horizon=horizon)["avg_travel_time"]
              for name, s in VALIDATION]
    return float(np.mean(scores))


def train(episodes=120, horizon=1800, neighbours=False, seed=0, out="models/smartsignal.npz", rows=3, cols=3,
          eps_start=1.0, eps_end=0.02, eps_frac=0.6, updates_per_step=1, validate_every=5, log=print,
          time_budget=None, state=None):
    cfg = SimConfig(rows=rows, cols=cols)
    rng = random.Random(seed)
    probe = CityEnv(cfg, D.uniform(), neighbours=neighbours)
    agent = (state or {}).get("agent") or DQNAgent(probe.obs_dim, seed=seed)
    start_ep = (state or {}).get("episode", 0)
    best = (state or {}).get("best", float("inf"))
    history = (state or {}).get("history", [])
    baseline = (state or {}).get("baseline") or float(np.mean([run(cfg, D.make(n, seed=s), Actuated(), seed=s, horizon=horizon)["avg_travel_time"] for n, s in VALIDATION]))
    log(f"validation score to beat (Actuated): {baseline:.1f} s average travel time")
    t0 = time.time()
    for ep in range(start_ep, episodes):
        eps = max(eps_end, eps_start - (eps_start - eps_end) * ep / max(1, eps_frac * episodes))
        env = CityEnv(cfg, D.sample_training(rng), seed=rng.randint(0, 10**6), neighbours=neighbours, horizon=horizon)
        obs, done, ret, losses = env.reset(), False, 0.0, []
        while not done:
            a = agent.act(obs, eps)
            obs2, r, done = env.step(a)
            agent.memory.add_batch(obs, a, r, obs2)
            for _ in range(updates_per_step):
                l = agent.update()
                if l is not None:
                    losses.append(l)
            obs, ret = obs2, ret + float(r.mean())
        row = {"episode": ep + 1, "eps": round(eps, 3), "demand": env.demand.name, "return": round(ret, 1),
               "td_error": round(float(np.mean(losses)), 4) if losses else None, "travel": round(env.sim.summary()["avg_travel_time"], 1)}
        if (ep + 1) % validate_every == 0 or ep + 1 == episodes:
            v = validate(agent, cfg, neighbours)
            row["validation"] = round(v, 1)
            if v < best:
                best = v
                Path(out).parent.mkdir(parents=True, exist_ok=True)
                agent.save(out, neighbours=neighbours, decision=probe.decision, validation=round(v, 2), episode=ep + 1)
                row["saved"] = True
        history.append(row)
        log(json.dumps(row))
        if time_budget and time.time() - t0 > time_budget:
            return {"agent": agent, "episode": ep + 1, "best": best, "history": history, "baseline": baseline, "done": False}
    log(f"best validation {best:.1f} s vs Actuated {baseline:.1f} s; saved to {out} ({time.time() - t0:.0f}s)")
    return {"agent": agent, "episode": episodes, "best": best, "history": history, "baseline": baseline, "done": True}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=120)
    p.add_argument("--horizon", type=int, default=1800)
    p.add_argument("--neighbours", action="store_true", help="also observe the 4 neighbouring intersections")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="models/smartsignal.npz")
    p.add_argument("--log", default=None, help="also write the training log (JSON lines) here")
    a = p.parse_args()
    logf = open(a.log, "w") if a.log else None

    def log(msg):
        print(msg, flush=True)
        if logf:
            logf.write(msg + "\n"); logf.flush()
    train(a.episodes, a.horizon, a.neighbours, a.seed, a.out, log=log)


if __name__ == "__main__":
    main()
