from pathlib import Path

import numpy as np
import pytest

from smartsignal import demand as D
from smartsignal.controllers import Controller, run
from smartsignal.dqn import DQNAgent, RLPolicy
from smartsignal.env import CityEnv, observe
from smartsignal.nn import MLP, Adam
from smartsignal.sim import SimConfig
from smartsignal.train import train


def test_backprop_matches_numerical_gradients():
    rng = np.random.default_rng(0)
    net = MLP([5, 7, 3], rng)
    for i, p in enumerate(net.params):
        net.params[i] = p.astype(np.float64)
    x, target = rng.normal(size=(4, 5)), rng.normal(size=(4, 3))
    loss = lambda: 0.5 * ((net.forward(x) - target) ** 2).sum()
    out = net.forward(x, keep=True)
    grads = net.backward(out - target)
    for p, g in zip(net.params, grads):
        for idx in [tuple(rng.integers(0, s) for s in p.shape) for _ in range(5)]:
            old = p[idx]
            p[idx] = old + 1e-6; up = loss()
            p[idx] = old - 1e-6; down = loss()
            p[idx] = old
            assert abs((up - down) / 2e-6 - g[idx]) < 1e-5


def test_dqn_learns_a_simple_task():
    """Four situations, each with one right answer: the agent must learn the mapping."""
    agent = DQNAgent(obs_dim=4, hidden=(32,), lr=5e-3, batch=32, gamma=0.0, seed=1)
    rng = np.random.default_rng(1)
    eye = np.eye(4, dtype=np.float32)
    for _ in range(600):
        s = rng.integers(0, 4, 8)
        a = agent.act(eye[s], eps=0.3)
        r = (a == (3 - s)).astype(np.float32)
        agent.memory.add_batch(eye[s], a, r, eye[s])
        agent.update()
    assert (agent.act(eye) == np.array([3, 2, 1, 0])).all()


def test_observations_have_the_documented_shape():
    for nb, dim in ((False, 34), (True, 54)):
        env = CityEnv(SimConfig(rows=2, cols=2), D.uniform(), neighbours=nb)
        obs = env.reset()
        assert obs.shape == (4, dim) == (4, env.obs_dim)
        obs, r, done = env.step([0, 1, 2, 3])
        assert r.shape == (4,) and (r <= 0).all() and not done


def test_a_little_training_already_beats_random_switching(tmp_path):
    state = train(episodes=15, horizon=900, out=str(tmp_path / "m.npz"), validate_every=5, log=lambda *_: None)
    agent = DQNAgent.load(tmp_path / "m.npz")

    class Random(Controller):
        interval = 2
        rng = np.random.default_rng(0)

        def act(self, sim):
            for n in sim.nodes:
                sim.set_phase(n.iid, int(self.rng.integers(0, 4)))
    cfg = SimConfig()
    rl = run(cfg, D.make("uniform"), RLPolicy(agent), seed=11, horizon=1200)["avg_travel_time"]
    rnd = run(cfg, D.make("uniform"), Random(), seed=11, horizon=1200)["avg_travel_time"]
    assert rl < rnd
    assert state["history"][-1]["episode"] == 15


MODEL = Path(__file__).resolve().parents[1] / "models" / "smartsignal.npz"


@pytest.mark.skipif(not MODEL.exists(), reason="no trained model yet")
def test_trained_model_runs_on_a_bigger_city_than_it_trained_on():
    agent = DQNAgent.load(MODEL)
    res = run(SimConfig(rows=5, cols=5), D.make("uniform"), RLPolicy(agent), seed=3, horizon=900)
    assert res["throughput"] > 0
