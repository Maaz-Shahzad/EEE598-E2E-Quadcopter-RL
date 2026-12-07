# End-to-End RL for Time-Optimal Quadcopter Flight (Reproduction)

EEE598 Reinforcement Learning, Arizona State University. Team 11: Maaz Shahzad Mughal, Amogh Dudda.

This repository reproduces the **simulated** end-to-end (E2E) result of:

> R. Ferede, C. De Wagter, D. Izzo, and G. C. H. E. de Croon, "End-to-end Reinforcement Learning for Time-Optimal Quadcopter Flight," *2024 IEEE International Conference on Robotics and Automation (ICRA)*, pp. 6172–6177, 2024. DOI: [10.1109/ICRA57147.2024.10611665](https://doi.org/10.1109/ICRA57147.2024.10611665), arXiv: [2311.16948](https://arxiv.org/abs/2311.16948)

A PPO policy (Stable-Baselines3) commands the four motor speeds of a simulated Parrot Bebop quadcopter directly, without an inner-loop controller, and races six laps through a four-gate track. As extra credit, the repository also contains the paper's **INDI Network** baseline, which commands body rates and thrust to an INDI inner loop.

**Video:** https://youtu.be/14IJcBbpCWE

| Policy (100 randomized runs) | 6-lap completion | Mean 6-lap time |
|---|---|---|
| E2E, 60M steps | 99% | 15.19 s (95% CI 14.99–15.39) |
| INDI Net, paper-style (simplified model, 20M) | 91% | 19.19 s |
| INDI Net, trained on full simulator (60M) | 100% | 18.81 s |
| Paper, E2E (single simulated run) | – | 15.75 s |

## Files

| File | Purpose |
|---|---|
| `quad_dyn.py` | 6-DOF Bebop quadcopter dynamics (nominal model, motor lag, forward Euler at 0.01 s) |
| `quad_env.py` | Gymnasium racing environment: 45° gates, reward, 24-D observation, randomized starts and disturbances |
| `train_ppo.py` | PPO training with the KL-adaptive learning rate |
| `evaluate_ppo.py` | Deterministic 6-lap evaluation with CSVs, plots and 95% bootstrap CIs |
| `evaluate_ppo_startAtGate.py` | Evaluation starting from a hover at a chosen gate |
| `visualize_ppo_velocity3d_fixed.py` | 3D / top-view flight animation |
| `quad_env_indi.py` | INDI Network environment: simplified training model and INDI inner loop for the full simulator |
| `train_indi.py`, `evaluate_indi.py` | Training and evaluation of the INDI Network, with optional paired comparison against E2E |
| `tester_env.py`, `tester_env_SB3.py` | Environment sanity checks |
| `models/` | Trained final policies (see below) |

## 1. Setup

Windows PowerShell, from the repository folder:

```powershell
python -m venv RL.venv
.\RL.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The networks are small, so **training runs well on the CPU** (the default). A GPU is optional: to use one, install a CUDA build of PyTorch from https://pytorch.org/get-started/locally/ and add `--device cuda` to the training command.

Optional checks:

```powershell
python tester_env.py
python tester_env_SB3.py
```

## 2. Train the E2E policy

```powershell
python train_ppo.py --smoke --reference                                   # quick test (100k steps)
python train_ppo.py --reference --timesteps 20000000 --run-name quad_e2e_ppo_gatecenter_60M
python train_ppo.py --reference --timesteps 40000000 --run-name quad_e2e_ppo_gatecenter_60M `
    --resume models\quad_e2e_ppo_gatecenter_60M\quad_e2e_ppo_gatecenter_60M_final.zip
```

`--reference` uses the paper-style settings: 100 parallel environments, 1000 steps per environment per rollout, batch size 5000, 10 epochs, γ = 0.999. With `--resume`, `--timesteps` is the number of **additional** steps. Checkpoints are saved every 1M steps in `models/<run-name>/checkpoints/`.

60M steps take about 6 hours on a 12-core laptop CPU.

## 3. Evaluate

```powershell
python evaluate_ppo.py --model models\quad_e2e_ppo_gatecenter_60M\quad_e2e_ppo_gatecenter_60M_final.zip `
    --episodes 100 --output-dir evaluation\e2e_60M
```

This writes per-episode trajectories (CSV), top-view and velocity plots, `evaluation_summary.csv`, and `statistical_summary.csv` with 95% bootstrap confidence intervals. Use a **new output directory** for each evaluation.

Start from a hover at a gate:

```powershell
python evaluate_ppo_startAtGate.py --model <model.zip> --start-gate 0 --disturbances random --episodes 100 --output-dir evaluation\e2e_atGate
```

## 4. Visualize

```powershell
python visualize_ppo_velocity3d_fixed.py --model <model.zip> --seed 1000 --velocity-color --save-video --output-dir visualization\e2e
```

Add `--camera top` for a top view, or `--camera follow` to follow the drone.

## 5. INDI Network (extra credit)

```powershell
# Paper-style: train on the simplified INDI-response model
python train_indi.py --reference --timesteps 20000000 --run-name quad_indi_ppo_20M
# Evaluate on the simplified model, or on the full Bebop simulator with the INDI loop
python evaluate_indi.py --model models\quad_indi_ppo_20M\quad_indi_ppo_20M_final.zip --episodes 100 --sim model --output-dir evaluation\indi_model
python evaluate_indi.py --model models\quad_indi_ppo_20M\quad_indi_ppo_20M_final.zip --episodes 100 --sim full --k-rate 30 --alloc clip `
    --e2e-model models\quad_e2e_ppo_gatecenter_60M\quad_e2e_ppo_gatecenter_60M_final.zip --output-dir evaluation\indi_vs_e2e

# Alternative: train directly on the full simulator
python train_indi.py --reference --sim full --k-rate 30 --alloc clip --timesteps 60000000 --run-name quad_indi_ppo_full
```

The `--e2e-model` option flies both policies from identical start states and disturbances, and reports the paired time difference with its 95% CI. Use the best inner-loop settings, `--k-rate 30 --alloc clip`, for evaluation on the full simulator.

## 6. TensorBoard

```powershell
tensorboard --logdir logs
```

Then open http://localhost:6006.

## Trained models

| Path | Description |
|---|---|
| `models/quad_e2e_ppo_gatecenter_60M/quad_e2e_ppo_gatecenter_60M_final.zip` | Final E2E policy (60M steps) |
| `models/quad_e2e_ppo_corrected_track_30M/quad_e2e_ppo_corrected_track_30M_final.zip` | E2E policy trained to start from 1m away from gate 1 |
| `models/quad_indi_ppo_full_20M/quad_indi_ppo_full_20M_final.zip` | INDI Net trained on the full simulator; despite the folder name, this is the 60M-step model |

## Notes

- **Start convention.** Episodes start at the center of gate 1 with gate 2 as the first target, as in the paper. To reproduce the earlier start 1 m before gate 1, edit the second `reset()` in `quad_env.py`: set `self.current_gate = 0` and use the commented-out `start = np.array([...])` instead of `start = self.gates[0, :3].copy()`.
- **Reward sign.** The reward's progress term uses the sign consistent with the paper's text; the printed equation in the paper has a sign error.
- **Not included.** The paper's learned residual models and real-flight experiments are not part of this reproduction.
