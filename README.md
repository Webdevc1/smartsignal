# SmartSignal

Traffic lights that learn. A city-grid traffic simulator written from scratch, three standard
ways of running traffic lights, and a reinforcement-learning policy (Deep Q-learning, also from
scratch in numpy) that beats all three on traffic it has never seen.

Open **`results/replay.html`** in a browser: the same cars drive through the same city three
times, under a fixed timetable, sensor-based actuated control, and the learned policy, side by
side.

## Results

One simulated hour per run, 5 demand patterns x 5 test seeds the policy never trained on.
Average travel time per vehicle, in seconds (lower is better):

| City | Fixed-time (tuned) | Actuated | Max-pressure (tuned) | **SmartSignal (RL)** |
| --- | --- | --- | --- | --- |
| 3x3 grid (trained here) | 132.0 | 97.6 | 105.8 | **93.8** |
| 4x4 grid (never seen) | 167.9 | 123.4 | 134.0 | **118.1** |
| 6x6 grid (never seen) | 235.0 | 174.3 | 189.3 | **165.6** |

- **Every scenario.** The learned policy is best in all 15 grid x demand combinations, including
  "tidal" traffic, a pattern it never trained on.
- **Time stopped at red lights:** 62% less than fixed timers, and **15-17% less** than actuated
  control, the strongest baseline.
- **One network for every intersection.** Trained on 9 intersections, it runs a 36-intersection
  city unchanged.
- **Neighbour information didn't help.** Letting each light also see its 4 neighbours did not
  improve on this, reported as is.

Full tables with confidence intervals: [`results/RESULTS.md`](results/RESULTS.md).

## Run it (Windows, Anaconda Prompt)

```bat
conda activate servellm
cd C:\The_5_Seas\smartsignal
pip install -r requirements.txt
python -m pytest -q
```

```bat
python -m smartsignal.train --out models\my_model.npz             :: retrain from scratch, about 2 minutes on a laptop CPU
python -m smartsignal.evaluate --nb-model models\smartsignal_nb.npz --grids 3x3,4x4,6x6
python -m smartsignal.replay --pattern arterial                   :: writes results\replay.html
```

The trained models are included in `models/`, so `evaluate` and `replay` work straight away.

## What's inside

| File | What it does |
| --- | --- |
| `smartsignal/sim.py` | The traffic simulator: grid roads, vehicles, turning, lane groups, saturation flow, yellow time, spillback |
| `smartsignal/demand.py` | Demand patterns: uniform, arterial (busy main road), surge (rush hour), random, tidal |
| `smartsignal/controllers.py` | Fixed-time (tuned), actuated (gap-out), max-pressure (tuned), and the simulation runner |
| `smartsignal/nn.py` | A small neural-network library: MLP, backprop, Adam, gradient clipping |
| `smartsignal/dqn.py` | Double DQN with experience replay and a target network; the RL controller |
| `smartsignal/env.py` | What each light observes (34 numbers) and its reward |
| `smartsignal/train.py`, `evaluate.py`, `replay.py` | Training with validation-based model selection, test evaluation, the HTML replay |
| `tests/` | 14 tests: vehicle conservation, red/green/yellow behaviour, saturation flow, spillback, gradient check, DQN learning |

How it works and the design decisions: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).
