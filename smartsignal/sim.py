"""A city-grid traffic simulator (mesoscopic: vehicles travel links, then queue at stop lines).

Geometry. A rows x cols grid of signalised intersections. Every intersection has four incoming
links (one per heading: north-, east-, south-, west-bound) coming from a neighbour or from the
city edge, and four outgoing links. Vehicles enter at the edge, pick a turn at each intersection
(straight / right / left, by turning ratios) and leave when they reach the edge again.

On a link a vehicle first travels (free-flow time = length / speed). When it reaches the stop
line it joins one of two queues: straight+right (2 lanes) or left (1 lane). A green light
discharges a queue at the saturation flow (one vehicle per 2 s per lane), and only if the next
link has room: full links block the queue behind them (spillback), which is what makes
coordination between intersections matter.

Signals. Four phases, the standard protected-left plan for right-hand traffic:
  0 = north-south straight+right   1 = north-south left
  2 = east-west straight+right     3 = east-west left
Changing phase costs a 3 s yellow/all-red interval during which nothing moves.
"""
from collections import deque
from dataclasses import dataclass, field
import math
import random

N, E, S, W = 0, 1, 2, 3                      # headings: the direction a vehicle is driving
DR = {N: -1, E: 0, S: 1, W: 0}               # row change when driving that way
DC = {N: 0, E: 1, S: 0, W: -1}
STRAIGHT, RIGHT, LEFT = 0, 1, 2
THROUGH_GROUP, LEFT_GROUP = 0, 1
PHASES = [  # (headings that get green, lane group)
    ((N, S), THROUGH_GROUP),
    ((N, S), LEFT_GROUP),
    ((E, W), THROUGH_GROUP),
    ((E, W), LEFT_GROUP),
]
N_PHASES = len(PHASES)


def turn_heading(h, turn):
    return h if turn == STRAIGHT else (h + 1) % 4 if turn == RIGHT else (h + 3) % 4


@dataclass
class SimConfig:
    rows: int = 3
    cols: int = 3
    link_length: float = 200.0       # metres
    speed: float = 11.0              # m/s (~40 km/h)
    lanes: tuple = (2, 1)            # lanes for (straight+right, left)
    sat_flow: float = 0.5            # vehicles per second per lane on green (1800 veh/h/lane)
    jam_spacing: float = 7.5         # metres per queued vehicle
    yellow: int = 3                  # seconds lost when the phase changes
    turn_probs: tuple = (0.6, 0.2, 0.2)   # straight, right, left


class Vehicle:
    __slots__ = ("vid", "spawn", "turn", "ready", "link")

    def __init__(self, vid, spawn):
        self.vid = vid
        self.spawn = spawn
        self.turn = STRAIGHT
        self.ready = 0
        self.link = None


class Link:
    __slots__ = ("lid", "src", "dst", "heading", "travel", "capacity", "moving", "queues", "count", "is_exit", "is_entry")

    def __init__(self, lid, src, dst, heading, travel, capacity, is_entry, is_exit):
        self.lid, self.src, self.dst, self.heading = lid, src, dst, heading
        self.travel, self.capacity = travel, capacity
        self.moving = deque()             # vehicles still driving towards the stop line (FIFO)
        self.queues = (deque(), deque())  # waiting at the stop line: straight+right, left
        self.count = 0                    # vehicles on the link (moving + queued)
        self.is_entry, self.is_exit = is_entry, is_exit


class Intersection:
    __slots__ = ("iid", "row", "col", "inc", "out", "phase", "target", "yellow_left", "time_in_phase", "acc", "switches")

    def __init__(self, iid, row, col):
        self.iid, self.row, self.col = iid, row, col
        self.inc = [None] * 4             # incoming link per heading
        self.out = [None] * 4             # outgoing link per heading
        self.phase = 0
        self.target = 0
        self.yellow_left = 0
        self.time_in_phase = 0
        self.acc = [[0.0, 0.0] for _ in range(4)]   # discharge credit per (incoming heading, group)
        self.switches = 0

    @property
    def green(self):
        return self.yellow_left == 0


@dataclass
class Metrics:
    spawned: int = 0
    exited: int = 0
    travel_time_sum: float = 0.0       # finished trips
    queue_seconds: float = 0.0         # vehicle-seconds spent stopped (queues + waiting to enter)
    max_queue: int = 0
    history: list = field(default_factory=list)   # (t, vehicles in network, stopped vehicles)


class TrafficSim:
    def __init__(self, cfg: SimConfig, demand, seed=0):
        self.cfg = cfg
        self.demand = demand            # demand(t, entry_index, n_entries) -> vehicles per second
        self.rng = random.Random(seed)
        self.t = 0
        self.next_vid = 0
        self.metrics = Metrics()
        self._build()

    # ---- network ---------------------------------------------------------------------------
    def _build(self):
        c = self.cfg
        self.nodes = [Intersection(r * c.cols + k, r, k) for r in range(c.rows) for k in range(c.cols)]
        self.links, self.entries = [], []
        travel = max(1, round(c.link_length / c.speed))
        capacity = int(c.link_length * sum(c.lanes) / c.jam_spacing)

        def node_at(r, k):
            return self.nodes[r * c.cols + k] if 0 <= r < c.rows and 0 <= k < c.cols else None

        for node in self.nodes:
            for h in (N, E, S, W):
                # outgoing link in heading h goes to the neighbour (or off the edge)
                nxt = node_at(node.row + DR[h], node.col + DC[h])
                link = Link(len(self.links), node.iid, nxt.iid if nxt else None, h, travel, capacity, False, nxt is None)
                self.links.append(link)
                node.out[h] = link
                if nxt:
                    nxt.inc[h] = link
        for node in self.nodes:                     # edge entries: incoming links from outside the grid
            for h in (N, E, S, W):
                if node.inc[h] is None:
                    link = Link(len(self.links), None, node.iid, h, travel, capacity, True, False)
                    self.links.append(link)
                    node.inc[h] = link
                    self.entries.append(link)
        self.waiting = [deque() for _ in self.entries]   # vehicles waiting outside the city to get in

    def neighbours(self, node):
        """The intersections north, east, south and west of `node` (None at the edge)."""
        out = []
        for h in (N, E, S, W):
            l = node.out[h]
            out.append(None if l.is_exit else self.nodes[l.dst])
        return out

    # ---- control ---------------------------------------------------------------------------
    def set_phase(self, iid, phase):
        """Ask intersection `iid` to show `phase`. A change goes through yellow first."""
        node = self.nodes[iid]
        node.target = phase
        if phase != node.phase and node.yellow_left == 0:
            node.yellow_left = self.cfg.yellow
            node.switches += 1

    # ---- simulation ------------------------------------------------------------------------
    def _enter(self, v, link):
        v.link = link
        v.ready = self.t + link.travel
        if not link.is_exit:
            v.turn = self._pick_turn()
        link.moving.append(v)
        link.count += 1

    def _pick_turn(self):
        x, p = self.rng.random(), self.cfg.turn_probs
        return STRAIGHT if x < p[0] else RIGHT if x < p[0] + p[1] else LEFT

    def step(self, seconds=1):
        for _ in range(seconds):
            self._tick()

    def _tick(self):
        cfg, m, t = self.cfg, self.metrics, self.t
        # 1. new vehicles arrive at the edges of the city (Poisson)
        n_entries = len(self.entries)
        for i, link in enumerate(self.entries):
            rate = self.demand(t, i, n_entries)
            k = _poisson(self.rng, rate) if rate > 0 else 0
            for _ in range(k):
                self.waiting[i].append(Vehicle(self.next_vid, t))
                self.next_vid += 1
                m.spawned += 1
            w = self.waiting[i]
            while w and link.count < link.capacity:
                self._enter(w.popleft(), link)
        # 2. vehicles reach the stop line (or leave the city)
        for link in self.links:
            mv = link.moving
            while mv and mv[0].ready <= t:
                v = mv.popleft()
                if link.is_exit:
                    link.count -= 1
                    m.exited += 1
                    m.travel_time_sum += t - v.spawn
                else:
                    link.queues[LEFT_GROUP if v.turn == LEFT else THROUGH_GROUP].append(v)
        # 3. signals: count down yellows, discharge greens
        for node in self.nodes:
            if node.yellow_left > 0:
                node.yellow_left -= 1
                if node.yellow_left == 0:
                    node.phase = node.target          # the latest request made during the yellow wins
                    node.time_in_phase = 0
                continue
            node.time_in_phase += 1
            headings, group = PHASES[node.phase]
            lanes = cfg.lanes[group]
            for h in headings:
                link = node.inc[h]
                q = link.queues[group]
                acc = node.acc[h]
                acc[group] = min(acc[group] + lanes * cfg.sat_flow, float(lanes))
                while q and acc[group] >= 1.0:
                    v = q[0]
                    out = node.out[turn_heading(h, v.turn)]
                    if out.count >= out.capacity:
                        break                                  # spillback: no room downstream
                    q.popleft()
                    acc[group] -= 1.0
                    link.count -= 1
                    self._enter(v, out)
        # 4. bookkeeping
        stopped = self.stopped()
        m.queue_seconds += stopped
        m.max_queue = max(m.max_queue, stopped)
        if t % 10 == 0:
            m.history.append((t, self.in_network(), stopped))
        self.t += 1

    # ---- measurements ----------------------------------------------------------------------
    def stopped(self):
        return sum(len(l.queues[0]) + len(l.queues[1]) for l in self.links) + sum(len(w) for w in self.waiting)

    def in_network(self):
        return sum(l.count for l in self.links) + sum(len(w) for w in self.waiting)

    def summary(self):
        """Average travel time counts unfinished trips up to now (so stuck traffic can't hide)."""
        m = self.metrics
        unfinished = [v for l in self.links for v in l.moving] + [v for l in self.links for q in l.queues for v in q] + [v for w in self.waiting for v in w]
        total = m.travel_time_sum + sum(self.t - v.spawn for v in unfinished)
        n = max(m.spawned, 1)
        return {
            "avg_travel_time": total / n,
            "avg_delay": m.queue_seconds / n,
            "throughput": m.exited,
            "spawned": m.spawned,
            "in_network": len(unfinished),
            "max_stopped": m.max_queue,
            "switches": sum(nd.switches for nd in self.nodes),
        }


def _poisson(rng, lam):
    """Knuth's method; fine for the small per-second rates used here."""
    L, k, p = math.exp(-lam), 0, 1.0
    while True:
        p *= rng.random()
        if p <= L:
            return k
        k += 1
