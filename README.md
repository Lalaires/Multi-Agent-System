## Multi-Agent System — Reinforcement Learning (DQN) for Collaborative Transport in GridWorld

### Overview
This project implements a cooperative multi‑agent task in a 5×5 GridWorld where four agents must share partial information (a two‑part "secret") to deliver an item to a target cell `B`. Agents of the same type share a DQN policy. The notebook `DQN.ipynb` contains the full implementation: environment, agent/DQN logic, training loop, evaluation, and visualization.

### Problem setup
- **Agents**: 4 agents, two of type "1" and two of type "2"; only when an agent has the full secret (obtained by meeting an opposite‑type agent) can it successfully deliver at `B`.
- **Grid**: 5×5; all positions (agents and `B`) are randomized per episode without overlap.
- **Actions**: {RIGHT, UP, LEFT, DOWN, WAIT}.
- **Observations** (per agent, 7‑D): [x, y, dx_to_opposite, dy_to_opposite, dx_to_target, dy_to_target, has_full_secret].
- **Rewards**:
  - Step penalty: −1
  - Boundary hit: −20 (and position clipped)
  - At target without full secret: −10
  - Share secret on meeting: +30
  - Successful delivery at target: +100
  - Potential‑based shaping using Manhattan distance to nearest opposite‑type agent (before sharing) or to target (after having full secret)
- **Termination**: Episode ends when any agent with full secret reaches `B` or other termination criteria are met.

### Key components (from `DQN.ipynb`)
- `GridWorldEnv` (Gymnasium Env)
  - Observation space: Box([0,0,−4,−4,−4,−4,0], [4,4,4,4,4,4,1])
  - Action space: Discrete(5)
  - PyGame rendering for human visualization
  - Helper utilities: nearest opposite‑type agent, potential function, optimal path estimator
- `DQN`
  - MLP: 7→64→64→32→5 with ReLU; BatchNorm on first two hidden layers
  - Optimizer: AdamW (lr 5e−4, weight decay 0.01); loss: SmoothL1 (Huber)
  - Target network with soft updates (`tau = 0.01`)
  - Utilities: `get_qvals`, `get_maxQ`, `update_target`
- `Agent`
  - Shared policy per type; replay buffer 50k, batch size 128
  - Prioritized Experience Replay (α=0.6) with importance sampling (β annealed)
  - Double DQN targets; gradient clipping
  - Exploration: ε‑greedy with optional small Gaussian noise on Q‑values; cosine annealed ε with heuristic bias toward goal‑directed moves during exploration
- `RecordEpisodeStatistics`
  - Tracks per‑episode return, steps, and time; maintains recent queues for plotting
- `EpisodePlotter`
  - Plots episode times, returns, and steps
- `Training`
  - Turn‑based round‑robin interaction among agents per step
  - Periodic target updates (every 10 episodes)
  - Training, evaluation (performance tests), and play (render) routines

### How training works
1. Initialize two DQNs (one per agent type) and four agents sharing type‑specific networks.
2. For each episode, agents act in round‑robin order; transitions are stored in prioritized replay.
3. Agents periodically sample mini‑batches to update Q‑networks using Double DQN targets; priorities are updated by TD‑error.
4. After each episode, ε is decayed; target networks updated every 10 episodes.
5. Metrics (time, return, length) are plotted after training.

### Evaluation metrics
- **Performance level**: Fraction of episodes completed in fewer than 15 steps.
- **Average excess path**: Average extra steps beyond an estimated optimal path (meet an opposite‑type agent, then go to target).

Example results from the notebook (after 19,999 training episodes):
- Performance level: 100.00%
- Average excess path length: 2.293

### Run the notebook
Requirements (Python 3.10+ recommended):
- numpy, numpy‑typing, torch, gymnasium, pygame, matplotlib, tqdm

Quick start:
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
Open `DQN.ipynb` and run all cells. Notes:
- Training for ~20k episodes can take an hour on CPU; for a quick smoke test, set `n_episodes = 500` in the training cell.
- On headless environments or WSL without GUI, PyGame windows may not display; skip the `play` phase or use environments with GUI support (WSLg/Windows 11) as needed.

### Minimal usage guide (inside the notebook)
1. Instantiate models and agents:
   - `dqn1 = DQN(7, 5)`, `dqn2 = DQN(7, 5)`
   - Create four `Agent`s (two of type "1" using `dqn1`, two of type "2" using `dqn2`).
2. Train:
   - `trainer = Training(EpisodePlotter())`
   - `trainer.train(agents, [dqn1, dqn2], n_episodes)`
3. Evaluate:
   - `trainer.performance_test(agents, n_episodes=1000)`
4. Visualize behavior:
   - `trainer.play(agents, n_episodes=10)`

### Tuning tips
- Reduce `n_episodes` for faster iterations; increase for final performance.
- Adjust `learning_rate`, `epsilon_decay`, and `min_epsilon` on agent creation.
- Batch size and replay buffer length are defined in `Agent`; larger batches may stabilize learning but increase compute.
- Target update cadence can be changed in `Training.train` (default every 10 episodes).

### Notes
- Results vary due to randomness; strict reproducibility would require threading a fixed seed through env resets and RNGs for numpy/torch.
- The environment supports both human rendering (PyGame) and non‑rendering training; visualization requires a GUI.

### File of interest
- `DQN.ipynb`: complete implementation (environment, agents/DQN, training, evaluation, visualization)
