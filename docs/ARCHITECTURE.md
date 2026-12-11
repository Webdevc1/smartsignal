# SmartSignal architecture

## 1. The simulator (`sim.py`)

The simulator is **mesoscopic**: it doesn't model every metre of every car, but it keeps the
three things that make traffic signals hard.

- **Travel, then queue.** A vehicle entering a 200 m road travels at free-flow speed (18 s), then
  joins a queue at the stop line. There are two queues per approach: straight+right (2 lanes) and
  left (1 lane).
- **Saturation flow.** A green light discharges each lane at 0.5 vehicles/s (1,800 vehicles per
  hour per lane, the textbook value), so long queues take real time to clear.
- **Lost time.** Every phase change costs a 3 s yellow/all-red during which nothing moves, so
  switching too often is expensive.
- **Spillback.** A road holds at most `length x lanes / 7.5 m` vehicles. When the next road is
  full, the queue behind it can't move even on green. This is how one bad decision spreads
  through a city, and why intersections affect each other.

**Signal plan:** four phases with protected left turns (N-S straight, N-S left, E-W straight,
E-W left).

**Demand:** Poisson arrivals at every edge of the city, with time-varying rates per pattern.
Vehicles choose turns by turning ratios (60% straight, 20% right, 20% left) until they leave
the city.

**Metrics:**
- *Average travel time* counts every vehicle that entered, including the time it spent waiting
  to enter. Unfinished trips are counted up to the end of the run, so a controller can't look
  good by trapping cars.
- *Time stopped* is vehicle-seconds spent in queues, divided by the number of vehicles.

**Speed:** one simulated hour of a 3x3 city takes about 0.1 s, which is what makes training on
a laptop CPU practical.

## 2. The baselines (`controllers.py`)

Beating a weak baseline proves nothing, so each baseline is made as strong as reasonably
possible.

| Controller | How it decides | How it was made fair |
| --- | --- | --- |
| Fixed-time | A repeating timetable of green splits | Green times grid-searched per demand pattern on a separate tuning seed |
| Actuated | Holds green while vehicles are queued or arriving within 2 s (gap-out), up to 45 s; then serves the busiest other phase, skipping empty ones | What many real cities run |
| Max-pressure | Serves the phase with the largest (queue in) - (queue out) (Varaiya 2013) | Minimum green tuned per pattern (5-30 s) |

## 3. The learning problem (`env.py`)

Every intersection is an agent. Every **2 seconds** it picks one of the 4 phases; keeping the
current phase is one of the choices.

**Observation** (34 numbers):
- vehicles queued per lane group (8);
- vehicles arriving within 6 s and further away, per lane group (16);
- how full each outgoing road is (4), so it can see spillback coming;
- the current phase (4), whether it's in yellow (1), and how long the phase has run (1).

**Reward:** minus the number of vehicles stopped at its own stop lines, averaged over the
2 seconds.

**One shared network.** Every intersection uses the same network and contributes experience to
one replay memory. That gives 9x more data per simulated second, and the policy works on any
grid size.

## 4. Deep Q-learning from scratch (`nn.py`, `dqn.py`)

- **Network:** an MLP 34 -> 128 -> 128 -> 4 with ReLU, He initialisation and manual backprop.
  A finite-difference test checks the gradients. Trained with Adam and global gradient-norm
  clipping.
- **Double DQN:** the online network picks the next action and the target network (synced every
  500 updates) scores it. This reduces Q-learning's overestimation.
- **Training details:** Huber loss, experience replay of 100k transitions, discount 0.95 per
  2 s step (an effective horizon of about 40 s), and epsilon-greedy exploration decaying over
  the first 60% of training.
- **Generalisation by design:** every episode draws a new random demand (pattern, volumes,
  timing, seed). The policy never sees the test seeds, and never sees the "tidal" pattern or
  grids other than 3x3 during training.
- **Model selection:** every 5 episodes the greedy policy is scored on 4 fixed *validation* runs
  and the best weights are kept. Test results come from different seeds.

## 5. What changed during development (and why)

1. **Deciding every 5 s, the RL policy plateaued about 3% *worse* than actuated control**
   (best validation 99.4 s vs 96.3 s). Actuated control ends a green the moment the queue
   clears, while a 5 s decision wastes about 2.5 s per phase on average. Deciding every 2 s,
   and adding "arriving within 6 s" features, took the RL policy to **92.1 s**, beating
   actuated.
2. **Max-pressure first looked terrible (180 s on arterial traffic).** It was switching every
   decision, and each switch costs a 3 s yellow. Adding a tuned minimum green made it a proper
   baseline (about 106-109 s).
3. **Neighbour-aware observations** (the 4 neighbours' phases and queues, 54 inputs) trained to
   the same validation score but did slightly worse on the test grids, especially on tidal
   traffic. On this network, local information was enough.

## 6. Limits

- Mesoscopic, not microscopic: no acceleration, lane changes or pedestrians. A SUMO or CityFlow
  adapter would be the next step, to validate against an industry-standard simulator.
- Grid networks only; real cities have irregular intersections with different phase plans.
- The reward is local (own queues). Network-level rewards, or explicit coordination such as
  attention over neighbours (CoLight), are the natural next experiments.
