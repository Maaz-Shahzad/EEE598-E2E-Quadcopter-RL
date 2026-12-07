"""Evaluate a trained INDI Network, optionally side by side with the E2E policy.

Default: deterministic, 6 laps, no time limit, in the FULL Bebop simulator
with the INDI inner loop and random disturbances (same as the E2E test).
Uses the plotting/statistics helpers of evaluate_ppo.py so the outputs have
the same format (per-episode CSV, velocity plot, evaluation_summary.csv,
statistical_summary.csv with 95% bootstrap CIs).

Examples:
    python evaluate_indi.py --model models/quad_indi_ppo/quad_indi_ppo_final.zip --episodes 100
    python evaluate_indi.py --model models/quad_indi_ppo/quad_indi_ppo_final.zip --sim model
    # Same start states and disturbances for both controllers:
    python evaluate_indi.py --model models/quad_indi_ppo/quad_indi_ppo_final.zip \
        --e2e-model models/gatecenter/gatecenter_final.zip --episodes 100
"""


import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import PPO

import evaluate_ppo as ev
from quad_env import QuadrotorRacingEnv
from quad_env_indi import QuadrotorIndiRacingEnv

TARGET_LAPS = ev.TARGET_LAPS


def parse_wv(text):
    vals = [float(x) for x in text.split(",")]
    if len(vals) != 4:
        raise argparse.ArgumentTypeError("--wv needs 4 comma-separated weights: p,q,r,T")
    return vals


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/quad_indi_ppo/quad_indi_ppo_final.zip")
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--sim", choices=["full", "model"], default="full",
                   help="full: Bebop sim + INDI inner loop + disturbances (default); "
                        "model: the simplified training model (paper Eq. 3).")
    p.add_argument("--k-rate", type=float, default=20.0, help="INDI rate-loop gain [1/s].")
    p.add_argument("--alloc", choices=["wls", "clip"], default="wls",
                   help="INDI motor allocation when saturated: wls = prioritised "
                        "(default); clip = old per-motor clipping.")
    p.add_argument("--wv", type=parse_wv, default=None,
                   help="WLS priority weights 'p,q,r,T' (default 1,1,0.1,10).")
    p.add_argument("--max-time", type=float, default=None)
    p.add_argument("--e2e-model", default=None,
                   help="Optional E2E PPO model; evaluated on identical start states "
                        "and disturbances for a direct comparison (requires --sim full).")
    p.add_argument("--output-dir", default="evaluation/quad_indi_ppo")
    return p.parse_args()


def copy_start_state(src_env, dst_env):
    """Give the INDI env exactly the same start state/disturbances as the E2E env."""
    s, d = src_env.quad, dst_env.full_quad
    d.p, d.v = s.p.copy(), s.v.copy()
    d.euler, d.rates, d.omega = s.euler.copy(), s.rates.copy(), s.omega.copy()
    dst_env.F_ext, dst_env.M_ext = src_env.F_ext.copy(), src_env.M_ext.copy()
    dst_env.current_gate, dst_env.current_step = src_env.current_gate, 0
    dst_env.indi.reset()
    return dst_env._get_obs()


def eval_indi_episode(model, env, seed, ep, max_time=None, start_from=None):
    obs, _ = env.reset(seed=seed)
    if start_from is not None:
        obs = copy_start_state(start_from, env)
    original_max_steps = env.max_steps
    env.max_steps = np.iinfo(np.int64).max
    traj = [env.quad.p.copy()]
    rows = []
    reward_sum, gates, laps = 0.0, 0, 0
    crossing_times, lap_times, lap_start = [], [], 0.0
    terminated = truncated = False
    stop_reason = None
    try:
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, env_term, env_trunc, info = env.step(action)
            reward_sum += float(reward)
            traj.append(env.quad.p.copy())
            t = env.current_step * env.dt
            if info["gate_passed"]:
                gates += 1
                crossing_times.append(t)
                if gates % len(env.gates) == 0:
                    laps += 1
                    lap_times.append(t - lap_start)
                    lap_start = t
            q = env.quad
            rpm = env.full_quad.omega if env.mode == "full" else np.full(4, np.nan)
            rows.append(dict(
                episode=ep, step=env.current_step, time_s=t,
                x=q.p[0], y=q.p[1], z=q.p[2], vx=q.v[0], vy=q.v[1], vz=q.v[2],
                roll=q.euler[0], pitch=q.euler[1], yaw=q.euler[2],
                p=q.rates[0], q=q.rates[1], r=q.rates[2],
                p_cmd=env.last_rates_cmd[0], q_cmd=env.last_rates_cmd[1],
                r_cmd=env.last_rates_cmd[2], T_cmd=env.last_T_cmd,
                T=env.current_thrust(),
                rpm_1=rpm[0], rpm_2=rpm[1], rpm_3=rpm[2], rpm_4=rpm[3],
                rpm_cmd_1=env.last_motor_cmd[0], rpm_cmd_2=env.last_motor_cmd[1],
                rpm_cmd_3=env.last_motor_cmd[2], rpm_cmd_4=env.last_motor_cmd[3],
                reward=float(reward), current_gate=int(info["current_gate"]),
                gate_passed=bool(info["gate_passed"]),
                gate_collision=bool(info["gate_collision"]),
                ground_collision=bool(info["ground_collision"]),
                out_of_bounds=bool(info.get("out_of_bounds", False))))
            collision = info["gate_collision"] or info["ground_collision"] or info.get("out_of_bounds", False)
            if laps >= TARGET_LAPS:
                stop_reason = "six_laps"; break
            if collision or env_term:
                stop_reason = "collision"; terminated = True; break
            if max_time is not None and t >= max_time:
                stop_reason = "time_limit"; truncated = True; break
            if env_trunc:
                stop_reason = "environment_truncation"; truncated = True; break
    finally:
        env.max_steps = original_max_steps
    last = rows[-1] if rows else {}
    collision_type = ("gate" if last.get("gate_collision") else
                      "ground" if last.get("ground_collision") else
                      "out_of_bounds" if last.get("out_of_bounds") else "none")
    done6 = laps >= TARGET_LAPS
    return dict(episode=ep, seed=seed, steps=env.current_step, duration_s=env.current_step * env.dt,
                total_reward=reward_sum, gates_passed=gates, completed_laps=laps,
                completed_six_laps=done6, six_lap_time_s=(lap_start if done6 else np.nan),
                gate_crossing_times=crossing_times, lap_times=lap_times,
                terminated=terminated, truncated=truncated, stop_reason=stop_reason,
                collision_type=collision_type, trajectory=np.asarray(traj), rows=rows)


def write_summary(results, path):
    fields = ["episode", "seed", "steps", "duration_s", "total_reward", "gates_passed",
              "completed_laps", "completed_six_laps", "six_lap_time_s", "lap_times_s",
              "terminated", "truncated", "stop_reason", "collision_type"]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in results:
            row = {k: r[k] for k in fields if k in r}
            row["six_lap_time_s"] = "" if not np.isfinite(r["six_lap_time_s"]) else r["six_lap_time_s"]
            row["lap_times_s"] = ";".join(f"{x:.4f}" for x in r["lap_times"])
            w.writerow(row)


def print_summary(name, results):
    all_laps = [x for r in results for x in r["lap_times"]]
    first = [r["lap_times"][0] for r in results if r["lap_times"]]
    later = [x for r in results for x in r["lap_times"][1:]]
    six = np.array([r["six_lap_time_s"] for r in results if np.isfinite(r["six_lap_time_s"])])
    n = len(results)
    n6 = sum(r["completed_six_laps"] for r in results)
    nc = sum(r["collision_type"] != "none" for r in results)
    print(f"\n{name}")
    print(f"  6-lap completion : {n6}/{n} ({100 * n6 / n:.1f}%)   collisions: {nc}/{n}")
    if all_laps:
        print(f"  lap 1 mean       : {np.mean(first):.3f} s   laps 2-6 mean: "
              f"{np.mean(later):.3f} s" if later else f"  lap 1 mean       : {np.mean(first):.3f} s")
        print(f"  best lap         : {np.min(all_laps):.3f} s")
    if six.size:
        print(f"  6-lap time       : mean {six.mean():.3f} s | median {np.median(six):.3f} s | "
              f"best {six.min():.3f} s | std {six.std(ddof=1) if six.size > 1 else 0:.3f} s")
    return six


def plot_overlay(r_indi, r_e2e, env, path):
    fig, ax = plt.subplots(figsize=(8, 7))
    for i, g in enumerate(env.gates):
        x, y, _, yaw = g
        tang = np.array([-np.sin(yaw), np.cos(yaw)]) * 0.5 * env.gate_size
        a, b = np.array([x, y]) - tang, np.array([x, y]) + tang
        ax.plot([a[0], b[0]], [a[1], b[1]], color="black", linewidth=2.5)
        ax.text(x + 0.08, y + 0.08, f"G{i + 1}")
    for r, lab, c in ((r_e2e, "E2E", "tab:blue"), (r_indi, "INDI Net", "tab:orange")):
        tr = r["trajectory"]
        t = r["six_lap_time_s"] if np.isfinite(r["six_lap_time_s"]) else r["duration_s"]
        ax.plot(tr[:, 0], tr[:, 1], color=c, lw=1.6, label=f"{lab} ({t:.2f} s)")
    ax.scatter(*r_e2e["trajectory"][0, :2], color="black", s=40, zorder=5, label="Start")
    ax.set(xlabel="World x [m]", ylabel="World y [m]",
           title=f"Episode {r_indi['episode']} | E2E vs INDI Net (same start)")
    ax.axis("equal"); ax.grid(True); ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def main():
    a = parse_args()
    root = Path(__file__).resolve().parent
    resolve = lambda s: (Path(s) if Path(s).is_absolute() else root / s)
    model_path = resolve(a.model)
    out = resolve(a.output_dir); out.mkdir(parents=True, exist_ok=True)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    if a.e2e_model and a.sim != "full":
        raise ValueError("--e2e-model comparison needs --sim full (same simulator for both).")

    model = PPO.load(str(model_path), device="cpu")
    env = QuadrotorIndiRacingEnv(mode=a.sim, k_rate=a.k_rate, alloc=a.alloc, wv=a.wv)
    e2e_model = e2e_env = None
    if a.e2e_model:
        e2e_path = resolve(a.e2e_model)
        if not e2e_path.exists():
            raise FileNotFoundError(f"E2E model not found: {e2e_path}")
        e2e_model = PPO.load(str(e2e_path), device="cpu")
        e2e_env = QuadrotorRacingEnv()

    print("INDI model  :", model_path)
    print("Simulation  :", f"Bebop sim + INDI inner loop (k_rate={a.k_rate:g}, alloc={a.alloc}, "
          f"wv={','.join(f'{x:g}' for x in env.indi.wv)}) + disturbances" if a.sim == "full"
          else "simplified INDI-response model (training model)")
    if e2e_model:
        print("E2E model   :", resolve(a.e2e_model), "(same start states and disturbances)")
    print("\n" + "=" * 72 + "\nDETERMINISTIC INDI-NET EVALUATION\n" + "=" * 72)

    res_indi, res_e2e = [], []
    for ep in range(1, a.episodes + 1):
        seed = a.seed + ep - 1
        start_env = None
        if e2e_model:
            r2 = ev.eval_episode(e2e_model, e2e_env, seed, ep, a.max_time)
            res_e2e.append(r2)
            # Re-create the same start: reset the E2E env with the same seed
            e2e_env.reset(seed=seed)
            start_env = e2e_env
        r = eval_indi_episode(model, env, seed, ep, a.max_time, start_from=start_env)
        res_indi.append(r)

        ev.write_rows(r["rows"], out / f"episode_{ep:03d}_trajectory.csv")
        ev.plot_velocity_episode(r, env, out / f"episode_{ep:03d}_velocity.png")
        if e2e_model and ep <= 5:
            plot_overlay(r, res_e2e[-1], env, out / f"episode_{ep:03d}_e2e_vs_indi.png")

        lt = ", ".join(f"{x:.3f}s" for x in r["lap_times"]) or "none"
        line = (f"Episode {ep:3d} | seed={seed} | INDI time={r['duration_s']:.2f}s laps={r['completed_laps']} "
                f"collision={r['collision_type']}")
        if e2e_model:
            r2 = res_e2e[-1]
            line += f" || E2E time={r2['duration_s']:.2f}s laps={r2['completed_laps']} collision={r2['collision_type']}"
        print(line)
        print("              INDI lap times:", lt)

    write_summary(res_indi, out / "evaluation_summary.csv")
    print("\n" + "=" * 72 + "\nSUMMARY\n" + "=" * 72)
    six_indi = print_summary("INDI Net", res_indi)
    stats = ev.write_stats(res_indi, out / "statistical_summary.csv")
    if e2e_model:
        write_summary(res_e2e, out / "evaluation_summary_e2e_same_starts.csv")
        ev.write_stats(res_e2e, out / "statistical_summary_e2e_same_starts.csv")
        six_e2e = print_summary("E2E (same starts)", res_e2e)
        both = [(i.get("six_lap_time_s"), e.get("six_lap_time_s")) for i, e in zip(res_indi, res_e2e)]
        paired = np.array([(x, y) for x, y in both if np.isfinite(x) and np.isfinite(y)])
        if len(paired) > 1:
            diff = paired[:, 0] - paired[:, 1]
            ci = ev.bootstrap_ci(diff, np.mean)
            print(f"\nPaired difference INDI - E2E (runs where both finished, n={len(paired)}): "
                  f"{ci[0]:+.3f} s, 95% CI [{ci[1]:+.3f}, {ci[2]:+.3f}]")
            print(f"E2E faster in {np.sum(diff > 0)}/{len(paired)} paired runs")

    if stats:
        print("\n" + "=" * 72 + "\nINDI STATISTICAL SUMMARY (95% bootstrap CI)\n" + "=" * 72)
        for row in stats:
            unit = (" " + row["unit"]) if row["unit"] else ""
            print(f"{row['quantity']:25s} {row['metric']:6s}: {row['estimate']:.4f}{unit} "
                  f"[{row['ci95_low']:.4f}, {row['ci95_high']:.4f}]")
    print("\nResults saved to:", out)
    env.close()


if __name__ == "__main__":
    main()
