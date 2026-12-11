"""Compare every controller on traffic the RL policy never trained on.

    python -m smartsignal.evaluate --model models/smartsignal.npz [--nb-model models/smartsignal_nb.npz]

For each grid size, demand pattern and TEST seed (2000+; training and validation use others),
every controller drives the same traffic for one simulated hour. Fixed-time and max-pressure
are tuned per pattern on a separate tuning seed first, so the baselines are as strong as we
can make them. Reports mean +/- 95% confidence interval.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from . import demand as D
from .controllers import Actuated, run, tune_fixed_time, tune_max_pressure
from .dqn import DQNAgent, RLPolicy
from .sim import SimConfig

PATTERNS = ["uniform", "arterial", "surge", "random", "tidal"]
T95 = {2: 12.71, 3: 4.30, 4: 3.18, 5: 2.78, 6: 2.57, 8: 2.36, 10: 2.26}


def ci(xs):
    n = len(xs)
    if n < 2:
        return 0.0
    return T95.get(n, 1.96) * float(np.std(xs, ddof=1)) / math.sqrt(n)


def evaluate(models, grids=((3, 3),), patterns=PATTERNS, seeds=5, horizon=3600, log=print):
    results = []
    for rows, cols in grids:
        cfg = SimConfig(rows=rows, cols=cols)
        for pat in patterns:
            t0 = time.time()
            ft = tune_fixed_time(cfg, lambda: D.make(pat, seed=999))
            mp = tune_max_pressure(cfg, lambda: D.make(pat, seed=999))
            ctls = [ft, Actuated(), mp] + [RLPolicy(a, nb, name) for name, (a, nb) in models.items()]
            for ctl in ctls:
                runs = [run(cfg, D.make(pat, seed=2000 + s), ctl, seed=2000 + s, horizon=horizon) for s in range(seeds)]
                row = {"grid": f"{rows}x{cols}", "pattern": pat, "controller": ctl.name}
                for k in ("avg_travel_time", "avg_delay", "throughput", "switches"):
                    xs = [r[k] for r in runs]
                    row[k], row[k + "_ci"] = float(np.mean(xs)), ci(xs)
                if hasattr(ctl, "greens"):
                    row["setting"] = f"greens {ctl.greens}"
                elif hasattr(ctl, "min_green"):
                    row["setting"] = f"min green {ctl.min_green}s"
                results.append(row)
            log(f"{rows}x{cols} {pat}: " + ", ".join(f"{r['controller']} {r['avg_travel_time']:.1f}" for r in results[-len(ctls):]) + f"  ({time.time() - t0:.0f}s)")
    return results


def markdown(results):
    out = []
    for grid in dict.fromkeys(r["grid"] for r in results):
        rows = [r for r in results if r["grid"] == grid]
        ctls = list(dict.fromkeys(r["controller"] for r in rows))
        for key, title in (("avg_travel_time", "average travel time per vehicle"), ("avg_delay", "average time spent stopped per vehicle")):
            out += [f"### {grid} grid: {title} (seconds, lower is better)", "",
                    "| Demand | " + " | ".join(ctls) + " |", "| --- |" + " --- |" * len(ctls)]
            means = {c: [] for c in ctls}
            for pat in dict.fromkeys(r["pattern"] for r in rows):
                cells = {r["controller"]: r for r in rows if r["pattern"] == pat}
                best = min(cells.values(), key=lambda r: r[key])["controller"]
                line = []
                for c in ctls:
                    r = cells[c]
                    means[c].append(r[key])
                    txt = f"{r[key]:.1f} ± {r[key + '_ci']:.1f}"
                    line.append(f"**{txt}**" if c == best else txt)
                out.append(f"| {pat} | " + " | ".join(line) + " |")
            out.append("| **average** | " + " | ".join(f"{np.mean(means[c]):.1f}" for c in ctls) + " |")
            out.append("")
            rl = [c for c in ctls if "RL" in c]
            for c in rl:
                for base in ctls:
                    if base in rl:
                        continue
                    gain = 100 * (1 - np.mean(means[c]) / np.mean(means[base]))
                    what = "travel time" if key == "avg_travel_time" else "time stopped"
                    out.append(f"- {c} vs {base}: {-gain:.1f}% longer {what}" if gain < 0 else f"- {c} vs {base}: **{gain:.1f}% less** {what}")
            out.append("")
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/smartsignal.npz")
    p.add_argument("--nb-model", default=None)
    p.add_argument("--grids", default="3x3,4x4")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--horizon", type=int, default=3600)
    p.add_argument("--out", default="results")
    a = p.parse_args()
    models = {"SmartSignal (RL)": (DQNAgent.load(a.model), False)}
    if a.nb_model:
        models["SmartSignal + neighbours (RL)"] = (DQNAgent.load(a.nb_model), True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for g in a.grids.split(","):                      # one file per grid, so grids can run separately
        res = evaluate(models, [tuple(int(x) for x in g.split("x"))], seeds=a.seeds, horizon=a.horizon)
        (out / f"results_{g}.json").write_text(json.dumps(res, indent=1))
    allres = []
    for f in sorted(out.glob("results_*.json"), key=lambda f: int(f.stem.split("_")[1].split("x")[0])):
        allres += json.loads(f.read_text())
    md = markdown(allres)
    (out / "tables.md").write_text(md, encoding="utf-8")
    print("\n" + md)


if __name__ == "__main__":
    main()
