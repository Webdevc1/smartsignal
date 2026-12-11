"""Deep Q-learning (Double DQN) from scratch, with one network shared by every intersection.

  Q(s, a)   the network's estimate of future reward for showing phase a in situation s
  replay    a memory of past transitions; training samples from it at random, which breaks
            the correlation between consecutive steps
  target    a slowly updated copy of the network used to compute training targets (stability)
  double    the online network picks the next action, the target network scores it, which
            avoids Q-learning's habit of overestimating
"""
import numpy as np

from .controllers import Controller
from .env import observe
from .nn import MLP, Adam


class Replay:
    def __init__(self, capacity, obs_dim):
        self.s = np.zeros((capacity, obs_dim), np.float32)
        self.a = np.zeros(capacity, np.int64)
        self.r = np.zeros(capacity, np.float32)
        self.s2 = np.zeros((capacity, obs_dim), np.float32)
        self.capacity, self.n, self.i = capacity, 0, 0

    def add_batch(self, s, a, r, s2):
        for k in range(len(a)):
            j = self.i
            self.s[j], self.a[j], self.r[j], self.s2[j] = s[k], a[k], r[k], s2[k]
            self.i = (self.i + 1) % self.capacity
            self.n = min(self.n + 1, self.capacity)

    def sample(self, rng, batch):
        idx = rng.integers(0, self.n, batch)
        return self.s[idx], self.a[idx], self.r[idx], self.s2[idx]


class DQNAgent:
    def __init__(self, obs_dim, n_actions=4, hidden=(128, 128), lr=5e-4, gamma=0.95, batch=128,
                 replay=100_000, target_every=500, seed=0):
        self.rng = np.random.default_rng(seed)
        self.q = MLP([obs_dim, *hidden, n_actions], self.rng)
        self.target = MLP([obs_dim, *hidden, n_actions], self.rng)
        self.target.copy_from(self.q)
        self.opt = Adam(self.q.params, lr=lr)
        self.memory = Replay(replay, obs_dim)
        self.gamma, self.batch, self.target_every = gamma, batch, target_every
        self.n_actions, self.updates = n_actions, 0
        self.meta = {"obs_dim": obs_dim, "hidden": list(hidden)}

    def act(self, obs, eps=0.0):
        a = self.q.forward(obs).argmax(1)
        explore = self.rng.random(len(a)) < eps
        a[explore] = self.rng.integers(0, self.n_actions, explore.sum())
        return a

    def update(self):
        if self.memory.n < self.batch * 10:
            return None
        s, a, r, s2 = self.memory.sample(self.rng, self.batch)
        a_next = self.q.forward(s2).argmax(1)                               # double DQN
        q_next = self.target.forward(s2)[np.arange(self.batch), a_next]
        y = r + self.gamma * q_next                                         # no terminal states: traffic never "ends"
        q = self.q.forward(s, keep=True)
        err = q[np.arange(self.batch), a] - y
        g = np.clip(err, -1.0, 1.0) / self.batch                            # Huber loss gradient
        grad = np.zeros_like(q)
        grad[np.arange(self.batch), a] = g
        self.opt.step(self.q.params, self.q.backward(grad))
        self.updates += 1
        if self.updates % self.target_every == 0:
            self.target.copy_from(self.q)
        return float(np.mean(np.abs(err)))

    def save(self, path, **extra):
        np.savez(path, **self.q.state(), _meta=np.array(str({**self.meta, **extra})))

    @classmethod
    def load(cls, path):
        data = np.load(path, allow_pickle=False)
        import ast
        meta = ast.literal_eval(str(data["_meta"]))
        agent = cls(meta["obs_dim"], hidden=tuple(meta["hidden"]))
        agent.q.load({k: data[k] for k in data.files if k.startswith("p")})
        agent.target.copy_from(agent.q)
        agent.meta = meta
        return agent


class RLPolicy(Controller):
    """A trained agent used as a controller (greedy, no exploration)."""

    def __init__(self, agent, neighbours=None, name="SmartSignal (RL)", interval=None):
        self.agent, self.name = agent, name
        self.neighbours = agent.meta.get("neighbours", False) if neighbours is None else neighbours
        self.interval = interval or agent.meta.get("decision", 2)

    def act(self, sim):
        actions = self.agent.act(observe(sim, self.neighbours))
        for node, a in zip(sim.nodes, actions):
            sim.set_phase(node.iid, int(a))
