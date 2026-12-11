"""Traffic demand patterns: vehicles per second entering at each edge link, over time.

Entry links are listed per intersection in N, E, S, W order (see TrafficSim._build), and each
entry knows its heading, so patterns can favour one axis (an arterial road) or change over time
(a rush-hour surge).
"""
import math
import random


class Demand:
    def __init__(self, name, fn, desc=""):
        self.name, self.fn, self.desc = name, fn, desc
        self.headings = None

    def bind(self, sim):
        self.headings = [l.heading for l in sim.entries]
        return self

    def __call__(self, t, i, n):
        return self.fn(t, i, n, self.headings[i] if self.headings else 0)


def uniform(veh_per_hour=500):
    r = veh_per_hour / 3600
    return Demand("uniform", lambda t, i, n, h: r, f"{veh_per_hour} veh/h at every entry")


def arterial(main=900, side=250):
    """A main north-south road with heavy traffic, light east-west side streets."""
    a, b = main / 3600, side / 3600
    return Demand("arterial", lambda t, i, n, h: a if h in (0, 2) else b, f"N-S {main} veh/h, E-W {side} veh/h")


def surge(base=300, peak=800, start=600, length=1200):
    """Quiet, then a rush hour that ramps up and back down (a smooth bump)."""
    def fn(t, i, n, h):
        x = (t - start) / length
        bump = math.sin(math.pi * x) ** 2 if 0 <= x <= 1 else 0.0
        return (base + (peak - base) * bump) / 3600
    return Demand("surge", fn, f"{base} -> {peak} -> {base} veh/h, peak around t={start + length // 2}s")


def random_od(seed=0, low=150, high=850):
    """Every entry gets its own random rate: unbalanced, unpredictable traffic."""
    rng = random.Random(seed)
    rates = {}

    def fn(t, i, n, h):
        if i not in rates:
            rates[i] = rng.uniform(low, high) / 3600
        return rates[i]
    return Demand("random", fn, f"each entry {low}-{high} veh/h at random")


def tidal(am=800, pm=200, switch=1200):
    """Morning: heavy towards the centre from N and W; later the flow reverses."""
    def fn(t, i, n, h):
        heavy = h in (2, 1) if t < switch else h in (0, 3)
        return (am if heavy else pm) / 3600
    return Demand("tidal", fn, f"direction of heavy flow reverses at t={switch}s")


SCENARIOS = {"uniform": uniform, "arterial": arterial, "surge": surge, "random": random_od, "tidal": tidal}


def make(name, seed=0, **kw):
    if name == "random":
        return random_od(seed=seed, **kw)
    return SCENARIOS[name](**kw)


def sample_training(rng):
    """Randomised demand for training, so the policy doesn't overfit one pattern."""
    kind = rng.choice(["uniform", "arterial", "surge", "random"])
    if kind == "uniform":
        return uniform(rng.uniform(250, 650))
    if kind == "arterial":
        return arterial(rng.uniform(600, 1000), rng.uniform(150, 400))
    if kind == "surge":
        return surge(rng.uniform(200, 350), rng.uniform(600, 850), start=rng.randint(100, 500), length=rng.randint(600, 1200))
    return random_od(seed=rng.randint(0, 10**6), low=150, high=rng.uniform(600, 900))
