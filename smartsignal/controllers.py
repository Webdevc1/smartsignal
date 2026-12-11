"""Signal controllers. Each one looks at the simulator and sets phases.

  FixedTime    the classic: a repeating timetable (tuned to the demand, to be a fair baseline)
  Actuated     what many real cities run: hold green while cars keep coming, else move on
  MaxPressure  a well-known optimal-in-theory rule (Varaiya 2013): serve the phase whose queues
               minus downstream queues are largest
  RLPolicy     a trained neural network (see dqn.py), one shared network for every intersection
"""
from itertools import product

import numpy as np

from .sim import LEFT, PHASES, N_PHASES, TrafficSim, turn_heading, STRAIGHT, RIGHT


class Controller:
    name = "controller"
    interval = 1

    def reset(self, sim):
        pass

    def act(self, sim):
        raise NotImplementedError


class FixedTime(Controller):
    interval = 1

    def __init__(self, greens=(27, 12, 27, 12)):
        self.greens = tuple(greens)
        self.name = "Fixed-time"

    def reset(self, sim):
        y = sim.cfg.yellow
        self.starts, t = [], 0
        for g in self.greens:
            self.starts.append(t)
            t += y + g
        self.cycle = t

    def act(self, sim):
        tc = sim.t % self.cycle
        if tc in self.starts:
            p = self.starts.index(tc)
            for node in sim.nodes:
                sim.set_phase(node.iid, p)


def tune_fixed_time(cfg, demand_factory, seed=999, horizon=1800):
    """Grid-search the green splits on a tuning run (not the test runs): a strong, fair baseline."""
    best = None
    for through, left in product((10, 15, 20, 25, 30, 40), (5, 8, 10, 15, 20)):
        ctl = FixedTime((through, left, through, left))
        score = run(cfg, demand_factory(), ctl, seed=seed, horizon=horizon)["avg_travel_time"]
        if best is None or score < best[0]:
            best = (score, ctl.greens)
    return FixedTime(best[1])


def _served(node, phase):
    headings, group = PHASES[phase]
    return sum(len(node.inc[h].queues[group]) for h in headings)


def _arriving(node, phase, t, within):
    headings, group = PHASES[phase]
    n = 0
    for h in headings:
        for v in node.inc[h].moving:
            if v.ready - t > within:
                break
            if (v.turn == LEFT) == (group == 1):
                n += 1
    return n


class Actuated(Controller):
    interval = 1

    def __init__(self, min_green=5, max_green=45, gap=2):
        self.min_green, self.max_green, self.gap = min_green, max_green, gap
        self.name = "Actuated"

    def act(self, sim):
        for node in sim.nodes:
            if not node.green or node.time_in_phase < self.min_green:
                continue
            busy = _served(node, node.phase) + _arriving(node, node.phase, sim.t, self.gap)
            if busy and node.time_in_phase < self.max_green:
                continue                                  # still traffic coming: extend the green
            demand = [(_served(node, p), p) for p in range(N_PHASES) if p != node.phase]
            q, p = max(demand)
            if q > 0:
                sim.set_phase(node.iid, p)


class MaxPressure(Controller):
    interval = 1

    def __init__(self, min_green=10):
        self.min_green = min_green        # re-decide only after this much green: each switch costs a yellow
        self.name = "Max-pressure"

    @staticmethod
    def pressure(node, phase):
        headings, group = PHASES[phase]
        turns = (LEFT,) if group == 1 else (STRAIGHT, RIGHT)
        total = 0.0
        for h in headings:
            down = [node.out[turn_heading(h, tr)] for tr in turns]
            downstream = np.mean([0 if l.is_exit else len(l.queues[0]) + len(l.queues[1]) for l in down])
            total += len(node.inc[h].queues[group]) - downstream
        return total

    def act(self, sim):
        for node in sim.nodes:
            if node.green and node.time_in_phase >= self.min_green:
                sim.set_phase(node.iid, max(range(N_PHASES), key=lambda p: self.pressure(node, p)))


def tune_max_pressure(cfg, demand_factory, seed=999, horizon=1800):
    scores = [(run(cfg, demand_factory(), MaxPressure(g), seed=seed, horizon=horizon)["avg_travel_time"], g) for g in (5, 10, 15, 20, 30)]
    return MaxPressure(min(scores)[1])


def run(cfg, demand, controller, seed=0, horizon=3600, record=None):
    """Simulate `horizon` seconds under `controller`. Returns the summary metrics."""
    sim = TrafficSim(cfg, demand, seed=seed)
    demand.bind(sim)
    controller.reset(sim)
    for _ in range(horizon):
        if sim.t % controller.interval == 0:
            controller.act(sim)
        if record is not None:
            record(sim)
        sim.step()
    return sim.summary()
