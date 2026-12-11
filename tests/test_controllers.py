from smartsignal import demand as D
from smartsignal.controllers import Actuated, FixedTime, MaxPressure, run
from smartsignal.sim import N, SimConfig, TrafficSim


def test_fixed_time_follows_its_timetable():
    sim = TrafficSim(SimConfig(rows=1, cols=1), D.uniform(), seed=0)
    ctl = FixedTime((20, 10, 20, 10))
    ctl.reset(sim)
    phases = []                                                # what each second's traffic sees
    for _ in range(ctl.cycle * 2):
        ctl.act(sim)
        phases.append(sim.nodes[0].phase if sim.nodes[0].green else None)
        sim.step()
    assert ctl.cycle == 72
    second = phases[72:]
    assert second.count(None) == 4 * 3                         # four 3-second yellows per cycle
    assert [second.count(p) for p in range(4)] == [20, 10, 20, 10]


def test_max_pressure_serves_the_heaviest_movement():
    sim = TrafficSim(SimConfig(rows=1, cols=1), D.Demand("none", lambda *a: 0.0), seed=0)
    node = sim.nodes[0]
    for _ in range(12):
        node.inc[N].queues[1].append(object())                 # 12 cars waiting to turn left, northbound
    pressures = [MaxPressure.pressure(node, p) for p in range(4)]
    assert max(range(4), key=lambda p: pressures[p]) == 1


def test_actuated_beats_fixed_time_and_everyone_beats_doing_nothing():
    cfg, pat = SimConfig(), "uniform"
    ft = run(cfg, D.make(pat), FixedTime(), seed=1, horizon=1800)["avg_travel_time"]
    act = run(cfg, D.make(pat), Actuated(), seed=1, horizon=1800)["avg_travel_time"]

    class Stuck(FixedTime):                                    # never changes from phase 0
        def act(self, sim):
            pass
    stuck = run(cfg, D.make(pat), Stuck(), seed=1, horizon=1800)["avg_travel_time"]
    assert act < ft < stuck
