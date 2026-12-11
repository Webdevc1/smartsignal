from smartsignal import demand as D
from smartsignal.controllers import FixedTime, run
from smartsignal.sim import E, N, S, W, SimConfig, TrafficSim


def one_way(rate, heading=N):
    """Traffic only on one heading (vehicles per second at every entry with that heading)."""
    return D.Demand("one-way", lambda t, i, n, h: rate if h == heading else 0.0)


def make(cfg, dem, seed=0):
    sim = TrafficSim(cfg, dem, seed=seed)
    dem.bind(sim)
    return sim


def test_vehicles_are_never_lost_or_created():
    sim = make(SimConfig(), D.make("random", seed=3), seed=3)
    for t in range(1500):
        if t % 20 == 0:
            for n in sim.nodes:
                sim.set_phase(n.iid, (t // 20) % 4)
        sim.step()
        assert sim.metrics.spawned == sim.metrics.exited + sim.in_network()


def test_red_means_stop_and_green_discharges_at_saturation_flow():
    cfg = SimConfig(rows=1, cols=1, turn_probs=(1.0, 0.0, 0.0))
    sim = make(cfg, one_way(0.9))                  # northbound only, all going straight
    sim.nodes[0].phase = sim.nodes[0].target = 2   # east-west green: northbound must wait
    sim.step(300)
    assert sim.metrics.exited == 0
    link = sim.nodes[0].inc[N]
    assert len(link.queues[0]) == link.count == link.capacity   # the road is full...
    assert len(sim.waiting[0]) + sum(len(w) for w in sim.waiting) > 100   # ...and more wait to get in
    sim.set_phase(0, 0)                            # north-south green
    out = sim.nodes[0].out[N]
    entered_before = sim.metrics.exited + out.count
    sim.step(3)                                    # yellow: nothing moves
    assert sim.metrics.exited + out.count == entered_before
    sim.step(100)
    moved = sim.metrics.exited + out.count - entered_before
    assert 99 <= moved <= 100                      # 2 lanes x 0.5 veh/s = 1 vehicle per second


def test_left_turns_wait_for_their_own_phase():
    cfg = SimConfig(rows=1, cols=1, turn_probs=(0.0, 0.0, 1.0))
    sim = make(cfg, one_way(0.3))
    sim.nodes[0].phase = sim.nodes[0].target = 0   # straight/right green only
    sim.step(200)
    assert sim.metrics.exited == 0 and len(sim.nodes[0].inc[N].queues[1]) > 20
    sim.set_phase(0, 1)
    sim.step(60)
    assert sim.metrics.exited > 0


def test_full_roads_block_the_queue_behind_them():
    cfg = SimConfig(rows=1, cols=2, turn_probs=(1.0, 0.0, 0.0))
    sim = make(cfg, one_way(0.5, heading=E))
    west, east = sim.nodes
    west.phase = west.target = 2                   # east-west green at the first intersection
    east.phase = east.target = 0                   # ...but red at the second one
    sim.step(1200)
    link = west.out[E]
    assert link.count == link.capacity             # the road between them filled up
    stuck = len(west.inc[E].queues[0])
    sim.step(100)
    assert len(west.inc[E].queues[0]) >= stuck     # and the first intersection can't send anyone


def test_same_seed_same_traffic():
    a = run(SimConfig(), D.make("surge"), FixedTime(), seed=7, horizon=1200)
    b = run(SimConfig(), D.make("surge"), FixedTime(), seed=7, horizon=1200)
    c = run(SimConfig(), D.make("surge"), FixedTime(), seed=8, horizon=1200)
    assert a == b and a != c


def test_grid_wiring():
    sim = make(SimConfig(rows=2, cols=3), D.uniform())
    assert len(sim.nodes) == 6 and len(sim.entries) == 2 * (2 + 3)
    top_left = sim.nodes[0]
    assert sim.neighbours(top_left)[1] is sim.nodes[1] and sim.neighbours(top_left)[2] is sim.nodes[3]
    assert top_left.out[N].is_exit and top_left.out[W].is_exit and top_left.inc[S].is_entry
