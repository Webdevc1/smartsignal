"""The reinforcement-learning view of the city: every intersection is an agent.

Every 2 seconds each agent observes its own intersection (and optionally its four neighbours)
and picks the phase to show next (keeping the current one is one of the choices). Its reward is minus the number of vehicles stopped at its stop lines.
All agents share one neural network, so a policy trained on a 3x3 grid can run any grid.
"""
import numpy as np

from .sim import LEFT, N_PHASES, SimConfig, TrafficSim

BASE_FEATURES = 34
NEAR = 6          # seconds: 'about to arrive' vs 'still on the way'
NEIGHBOUR_FEATURES = 20


def observe(sim, neighbours=False):
    rows = []
    for node in sim.nodes:
        f = []
        for h in range(4):                                     # stopped vehicles per lane group
            q = node.inc[h].queues
            f += [len(q[0]) / 10, len(q[1]) / 10]
        for h in range(4):                                     # vehicles on their way, by lane group and ETA
            near = [0, 0]
            far = [0, 0]
            for v in node.inc[h].moving:
                g = 1 if v.turn == LEFT else 0
                if v.ready - sim.t <= NEAR:
                    near[g] += 1
                else:
                    far[g] += 1
            f += [near[0] / 5, near[1] / 5, far[0] / 10, far[1] / 10]
        for h in range(4):                                     # how full the roads out are
            out = node.out[h]
            f.append(0.0 if out.is_exit else out.count / out.capacity)
        f += [1.0 if node.phase == p else 0.0 for p in range(N_PHASES)]
        f += [0.0 if node.green else 1.0, min(node.time_in_phase, 60) / 60]
        if neighbours:
            for nb in sim.neighbours(node):
                if nb is None:
                    f += [0.0] * 5
                else:
                    f += [1.0 if nb.phase == p else 0.0 for p in range(N_PHASES)]
                    f.append(sum(len(l.queues[0]) + len(l.queues[1]) for l in nb.inc) / 40)
        rows.append(f)
    return np.asarray(rows, np.float32)


def local_stopped(sim):
    return np.array([sum(len(l.queues[0]) + len(l.queues[1]) for l in node.inc) for node in sim.nodes], np.float32)


class CityEnv:
    def __init__(self, cfg: SimConfig, demand, seed=0, neighbours=False, decision=2, horizon=3600):
        self.cfg, self.demand, self.seed = cfg, demand, seed
        self.neighbours, self.decision, self.horizon = neighbours, decision, horizon

    @property
    def obs_dim(self):
        return BASE_FEATURES + (NEIGHBOUR_FEATURES if self.neighbours else 0)

    def reset(self):
        self.sim = TrafficSim(self.cfg, self.demand, seed=self.seed)
        self.demand.bind(self.sim)
        return observe(self.sim, self.neighbours)

    def step(self, actions):
        sim = self.sim
        for node, a in zip(sim.nodes, actions):
            sim.set_phase(node.iid, int(a))
        stopped = np.zeros(len(sim.nodes), np.float32)
        for _ in range(self.decision):
            sim.step()
            stopped += local_stopped(sim)
        reward = -stopped / self.decision / 10
        done = sim.t >= self.horizon
        return observe(sim, self.neighbours), reward, done
