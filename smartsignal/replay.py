"""Record the same traffic under several controllers and write a self-contained HTML replay.

    python -m smartsignal.replay --model models/smartsignal.npz --out results/replay.html

Open the HTML file in any browser (no server, no internet needed): the three cities play side by
side, second by second, with live counters.
"""
import argparse
import json
from pathlib import Path

from . import demand as D
from .controllers import Actuated, run, tune_fixed_time
from .dqn import DQNAgent, RLPolicy
from .sim import SimConfig

TEMPLATE = Path(__file__).with_name("replay_template.html")


def record(cfg, make_demand, controller, seed, seconds):
    frames, stats = [], []

    def snap(sim):
        sig = "".join(str(n.phase + (4 if not n.green else 0)) for n in sim.nodes)
        links = []
        for l in sim.links:
            prog = [max(0, min(19, int(20 * (1 - (v.ready - sim.t) / l.travel)))) for v in l.moving]
            links.append([len(l.queues[0]), len(l.queues[1])] + prog)
        frames.append([sig, links])
        m = sim.metrics
        stats.append([sim.stopped(), m.exited, round(m.travel_time_sum / m.exited, 1) if m.exited else 0])

    summary = run(cfg, make_demand(), controller, seed=seed, horizon=seconds, record=snap)
    return {"name": controller.name, "frames": frames, "stats": stats, "summary": summary}


def network(cfg, make_demand):
    from .sim import TrafficSim
    sim = TrafficSim(cfg, make_demand(), seed=0)
    return {"rows": cfg.rows, "cols": cfg.cols,
            "links": [[l.src, l.dst, l.heading, l.capacity] for l in sim.links],
            "yellow": cfg.yellow}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/smartsignal.npz")
    p.add_argument("--pattern", default="arterial")
    p.add_argument("--grid", default="3x3")
    p.add_argument("--seed", type=int, default=2001)
    p.add_argument("--seconds", type=int, default=1200)
    p.add_argument("--out", default="results/replay.html")
    a = p.parse_args()
    rows, cols = (int(x) for x in a.grid.split("x"))
    cfg = SimConfig(rows=rows, cols=cols)
    make_demand = lambda: D.make(a.pattern, seed=a.seed)
    ctls = [tune_fixed_time(cfg, lambda: D.make(a.pattern, seed=999)), Actuated(), RLPolicy(DQNAgent.load(a.model))]
    runs = [record(cfg, make_demand, c, a.seed, a.seconds) for c in ctls]
    for r in runs:
        s = r["summary"]
        print(f"{r['name']:>18}: average trip {s['avg_travel_time']:.1f}s, stopped {s['avg_delay']:.1f}s, finished {s['throughput']}")
    data = {"net": network(cfg, make_demand), "pattern": make_demand().desc, "patternName": a.pattern, "seconds": a.seconds,
            "runs": [{k: r[k] for k in ("name", "frames", "stats", "summary")} for r in runs]}
    html = TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", json.dumps(data, separators=(",", ":")))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(html, encoding="utf-8")
    print(f"wrote {a.out} ({len(html) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
