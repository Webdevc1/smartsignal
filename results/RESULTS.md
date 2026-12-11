# SmartSignal results

Produced by `python -m smartsignal.evaluate --nb-model models/smartsignal_nb.npz --grids 3x3,4x4,6x6`.

- **Runs:** each cell is the mean ± 95% confidence interval over 5 one-hour runs with *test*
  seeds 2000-2004. Training used random seeds; validation used seeds 101-104.
- **Baselines:** fixed-time and max-pressure were tuned per demand pattern on seed 999 first.
- **What the policy saw in training:** only the 3x3 grid, and only the uniform, arterial,
  surge and random patterns. The 4x4 and 6x6 grids and the tidal pattern are new to it.

### 3x3 grid: average travel time per vehicle (seconds, lower is better)

| Demand | Fixed-time | Actuated | Max-pressure | SmartSignal (RL) | SmartSignal + neighbours (RL) |
| --- | --- | --- | --- | --- | --- |
| uniform | 128.4 ± 1.6 | 96.6 ± 0.4 | 103.3 ± 1.0 | **92.4 ± 1.0** | 92.8 ± 1.0 |
| arterial | 139.0 ± 2.8 | 99.0 ± 0.5 | 107.5 ± 1.7 | **96.3 ± 0.5** | 97.1 ± 1.1 |
| surge | 128.2 ± 0.3 | 96.3 ± 0.7 | 103.8 ± 1.8 | **91.0 ± 1.1** | 92.3 ± 0.5 |
| random | 129.8 ± 2.4 | 97.9 ± 0.8 | 105.5 ± 1.1 | **94.2 ± 0.5** | 95.6 ± 0.9 |
| tidal | 134.5 ± 2.1 | 98.4 ± 0.4 | 109.1 ± 2.3 | **94.9 ± 1.4** | 99.5 ± 4.1 |
| **average** | 132.0 | 97.6 | 105.8 | 93.8 | 95.5 |

- SmartSignal (RL) vs Fixed-time: **28.9% less** travel time
- SmartSignal (RL) vs Actuated: **4.0% less** travel time
- SmartSignal (RL) vs Max-pressure: **11.4% less** travel time
- SmartSignal + neighbours (RL) vs Fixed-time: **27.7% less** travel time
- SmartSignal + neighbours (RL) vs Actuated: **2.2% less** travel time
- SmartSignal + neighbours (RL) vs Max-pressure: **9.8% less** travel time

### 3x3 grid: average time spent stopped per vehicle (seconds, lower is better)

| Demand | Fixed-time | Actuated | Max-pressure | SmartSignal (RL) | SmartSignal + neighbours (RL) |
| --- | --- | --- | --- | --- | --- |
| uniform | 57.8 ± 1.2 | 25.8 ± 0.2 | 32.4 ± 0.6 | **21.3 ± 0.6** | 21.9 ± 0.7 |
| arterial | 68.4 ± 2.4 | 28.0 ± 0.4 | 36.6 ± 1.4 | **25.2 ± 0.7** | 26.2 ± 1.2 |
| surge | 57.3 ± 0.5 | 25.2 ± 0.5 | 32.9 ± 1.6 | **19.9 ± 0.8** | 20.9 ± 0.7 |
| random | 59.2 ± 2.1 | 27.1 ± 0.5 | 34.6 ± 1.3 | **23.4 ± 0.6** | 24.5 ± 0.8 |
| tidal | 63.9 ± 1.6 | 27.5 ± 0.3 | 38.4 ± 1.9 | **24.0 ± 1.1** | 28.7 ± 4.7 |
| **average** | 61.3 | 26.7 | 35.0 | 22.8 | 24.5 |

- SmartSignal (RL) vs Fixed-time: **62.9% less** time stopped
- SmartSignal (RL) vs Actuated: **14.8% less** time stopped
- SmartSignal (RL) vs Max-pressure: **34.9% less** time stopped
- SmartSignal + neighbours (RL) vs Fixed-time: **60.1% less** time stopped
- SmartSignal + neighbours (RL) vs Actuated: **8.5% less** time stopped
- SmartSignal + neighbours (RL) vs Max-pressure: **30.1% less** time stopped

### 4x4 grid: average travel time per vehicle (seconds, lower is better)

| Demand | Fixed-time | Actuated | Max-pressure | SmartSignal (RL) | SmartSignal + neighbours (RL) |
| --- | --- | --- | --- | --- | --- |
| uniform | 164.6 ± 1.5 | 121.9 ± 1.2 | 131.5 ± 0.8 | **116.2 ± 1.1** | 117.2 ± 1.1 |
| arterial | 172.7 ± 1.1 | 125.5 ± 1.1 | 137.5 ± 1.1 | **120.9 ± 1.0** | 123.2 ± 1.2 |
| surge | 164.3 ± 1.6 | 121.8 ± 1.0 | 131.5 ± 0.6 | **114.9 ± 0.3** | 116.0 ± 2.1 |
| random | 166.5 ± 1.0 | 123.5 ± 0.8 | 133.6 ± 1.1 | **119.0 ± 1.3** | 120.8 ± 3.4 |
| tidal | 171.2 ± 1.5 | 124.2 ± 0.3 | 136.1 ± 1.0 | **119.3 ± 1.1** | 140.0 ± 6.4 |
| **average** | 167.9 | 123.4 | 134.0 | 118.1 | 123.4 |

- SmartSignal (RL) vs Fixed-time: **29.7% less** travel time
- SmartSignal (RL) vs Actuated: **4.3% less** travel time
- SmartSignal (RL) vs Max-pressure: **11.9% less** travel time
- SmartSignal + neighbours (RL) vs Fixed-time: **26.5% less** travel time
- SmartSignal + neighbours (RL) vs Actuated: 0.0% longer travel time
- SmartSignal + neighbours (RL) vs Max-pressure: **7.9% less** travel time

### 4x4 grid: average time spent stopped per vehicle (seconds, lower is better)

| Demand | Fixed-time | Actuated | Max-pressure | SmartSignal (RL) | SmartSignal + neighbours (RL) |
| --- | --- | --- | --- | --- | --- |
| uniform | 77.1 ± 1.0 | 33.8 ± 0.7 | 43.1 ± 0.7 | **28.0 ± 0.8** | 28.9 ± 0.7 |
| arterial | 85.6 ± 1.1 | 37.5 ± 0.8 | 49.8 ± 0.6 | **32.9 ± 0.9** | 35.1 ± 1.0 |
| surge | 75.9 ± 0.9 | 33.1 ± 0.4 | 43.2 ± 0.4 | **26.1 ± 0.4** | 27.4 ± 1.6 |
| random | 79.1 ± 1.0 | 35.5 ± 0.9 | 45.7 ± 1.3 | **30.7 ± 1.3** | 32.7 ± 3.7 |
| tidal | 83.8 ± 1.0 | 36.1 ± 0.3 | 48.1 ± 0.8 | **31.2 ± 0.9** | 53.1 ± 7.0 |
| **average** | 80.3 | 35.2 | 46.0 | 29.8 | 35.4 |

- SmartSignal (RL) vs Fixed-time: **62.9% less** time stopped
- SmartSignal (RL) vs Actuated: **15.4% less** time stopped
- SmartSignal (RL) vs Max-pressure: **35.2% less** time stopped
- SmartSignal + neighbours (RL) vs Fixed-time: **55.9% less** time stopped
- SmartSignal + neighbours (RL) vs Actuated: 0.6% longer time stopped
- SmartSignal + neighbours (RL) vs Max-pressure: **22.9% less** time stopped

### 6x6 grid: average travel time per vehicle (seconds, lower is better)

| Demand | Fixed-time | Actuated | Max-pressure | SmartSignal (RL) | SmartSignal + neighbours (RL) |
| --- | --- | --- | --- | --- | --- |
| uniform | 233.3 ± 2.2 | 171.9 ± 1.5 | 183.9 ± 1.5 | **162.5 ± 2.0** | 164.1 ± 0.7 |
| arterial | 240.5 ± 2.4 | 178.8 ± 0.3 | 195.4 ± 2.6 | **171.1 ± 1.8** | 180.6 ± 10.6 |
| surge | 231.3 ± 3.9 | 171.3 ± 0.9 | 187.7 ± 4.7 | **162.5 ± 2.5** | 162.8 ± 1.8 |
| random | 233.2 ± 3.5 | 173.6 ± 2.1 | 187.5 ± 3.1 | **164.7 ± 4.3** | 166.6 ± 5.1 |
| tidal | 236.8 ± 1.8 | 176.0 ± 1.9 | 191.9 ± 1.3 | **167.3 ± 2.1** | 176.0 ± 7.0 |
| **average** | 235.0 | 174.3 | 189.3 | 165.6 | 170.0 |

- SmartSignal (RL) vs Fixed-time: **29.5% less** travel time
- SmartSignal (RL) vs Actuated: **5.0% less** travel time
- SmartSignal (RL) vs Max-pressure: **12.5% less** travel time
- SmartSignal + neighbours (RL) vs Fixed-time: **27.7% less** travel time
- SmartSignal + neighbours (RL) vs Actuated: **2.5% less** travel time
- SmartSignal + neighbours (RL) vs Max-pressure: **10.2% less** travel time

### 6x6 grid: average time spent stopped per vehicle (seconds, lower is better)

| Demand | Fixed-time | Actuated | Max-pressure | SmartSignal (RL) | SmartSignal + neighbours (RL) |
| --- | --- | --- | --- | --- | --- |
| uniform | 113.0 ± 1.8 | 50.0 ± 0.6 | 62.7 ± 1.1 | **40.6 ± 1.3** | 42.2 ± 0.7 |
| arterial | 120.5 ± 1.8 | 56.4 ± 0.6 | 74.4 ± 2.4 | **49.2 ± 1.4** | 59.8 ± 11.9 |
| surge | 109.6 ± 2.4 | 48.4 ± 0.3 | 64.7 ± 2.9 | **38.6 ± 1.4** | 40.2 ± 1.2 |
| random | 112.2 ± 2.5 | 51.3 ± 2.3 | 65.8 ± 2.7 | **42.5 ± 3.8** | 44.4 ± 4.4 |
| tidal | 116.5 ± 1.4 | 53.5 ± 1.0 | 70.6 ± 1.0 | **45.5 ± 0.8** | 55.4 ± 8.0 |
| **average** | 114.4 | 51.9 | 67.6 | 43.3 | 48.4 |

- SmartSignal (RL) vs Fixed-time: **62.2% less** time stopped
- SmartSignal (RL) vs Actuated: **16.7% less** time stopped
- SmartSignal (RL) vs Max-pressure: **36.0% less** time stopped
- SmartSignal + neighbours (RL) vs Fixed-time: **57.7% less** time stopped
- SmartSignal + neighbours (RL) vs Actuated: **6.8% less** time stopped
- SmartSignal + neighbours (RL) vs Max-pressure: **28.5% less** time stopped


## Training

Validation score (average travel time on 4 fixed validation runs; Actuated scores 96.3 s):

| Episode | 5 | 10 | 20 | 40 | 60 | 80 | 100 | 130 | 160 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SmartSignal (RL) | 235.0 | 107.1 | 101.1 | 98.6 | 95.6 | 93.1 | 94.3 | **92.1** | 93.7 |
| + neighbours | 426.0 | 201.4 | 110.6 | 99.1 | 97.4 | 93.8 | **92.4** | 93.4 | 94.0 |

Training takes about 2 minutes on a laptop CPU (160 episodes of 30 simulated minutes each).
Full logs: `train_log.jsonl`, `train_log_neighbours.jsonl`.
