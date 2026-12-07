"""Train the INDI Network (paper Sec. II-C) with PPO.

Same PPO setup as train_ppo.py (KL-adaptive LR, 3x120 ReLU actor/critic,
gamma=0.999, reference rollout settings), but the policy outputs body-rate and
thrust commands for an INDI inner loop instead of motor RPMs:

    action  : [p_cmd, q_cmd, r_cmd] in [-3, 3] rad/s, T_cmd in [0, 15] m/s^2
    obs     : 17-D (no motor RPMs, no external force/moment)
    training: simplified INDI-response model (paper Eq. 3), --sim model
              or the full Bebop simulator with the INDI loop,   --sim full

Examples:
    python train_indi.py --smoke --reference
    python train_indi.py --reference --timesteps 20000000 --run-name quad_indi_ppo
    python train_indi.py --reference --timesteps 10000000 --run-name quad_indi_ppo \
        --resume models/quad_indi_ppo/quad_indi_ppo_final.zip
"""



import argparse
import time
from pathlib import Path

from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor

# Reuse the exact PPO variant, callback and network size of the E2E training
from train_ppo import KLAdaptivePPO, CriticValueStatsCallback, POLICY_KWARGS
from quad_env_indi import QuadrotorIndiRacingEnv


def parse_wv(text):
    vals = [float(x) for x in text.split(",")]
    if len(vals) != 4:
        raise argparse.ArgumentTypeError("--wv needs 4 comma-separated weights: p,q,r,T")
    return vals


def env_wv(wv):
    from quad_env_indi import IndiInnerLoop
    return ",".join(f"{x:g}" for x in (wv or IndiInnerLoop.DEFAULT_WV))


def parse_args():
    p = argparse.ArgumentParser(description="Train PPO INDI Network on QuadrotorIndiRacingEnv")
    p.add_argument("--smoke", action="store_true",
                   help="Short test run (20k steps, or 100k with --reference).")
    p.add_argument("--timesteps", type=int, default=1_000_000,
                   help="Total (or, with --resume, additional) environment timesteps.")
    p.add_argument("--n-envs", type=int, default=1)
    p.add_argument("--reference", action="store_true",
                   help="100 envs, n_steps=1000, batch_size=5000, n_epochs=10, gamma=0.999.")
    p.add_argument("--sim", choices=["model", "full"], default="model",
                   help="model: paper Eq. 3 INDI-response model (default, as in the paper); "
                        "full: Bebop simulator + INDI inner loop.")
    p.add_argument("--k-rate", type=float, default=20.0,
                   help="INDI rate-loop gain [1/s] (only used with --sim full).")
    p.add_argument("--alloc", choices=["wls", "clip"], default="wls",
                   help="INDI motor allocation when saturated (only used with --sim full): "
                        "wls = prioritised (default), clip = old per-motor clipping.")
    p.add_argument("--wv", type=parse_wv, default=None,
                   help="WLS priority weights 'p,q,r,T' (default 1,1,0.1,10).")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cpu")
    p.add_argument("--run-name", type=str, default="quad_indi_ppo")
    p.add_argument("--resume", type=str, default=None,
                   help="Resume from an existing .zip; --timesteps is then ADDITIONAL steps.")
    return p.parse_args()


def main():
    args = parse_args()

    if args.reference:
        n_envs, n_steps, batch_size = 100, 1000, 5000
        total_timesteps = 100_000 if args.smoke else args.timesteps
    else:
        n_envs, n_steps, batch_size = args.n_envs, 2048, 64
        total_timesteps = 20_000 if args.smoke else args.timesteps

    root = Path(__file__).resolve().parent
    model_dir = root / "models" / args.run_name
    log_dir = root / "logs" / args.run_name
    checkpoint_dir = model_dir / "checkpoints"
    for d in (model_dir, log_dir, checkpoint_dir):
        d.mkdir(parents=True, exist_ok=True)

    def make_env():
        return Monitor(QuadrotorIndiRacingEnv(mode=args.sim, k_rate=args.k_rate, alloc=args.alloc, wv=args.wv))

    vec_env = make_vec_env(make_env, n_envs=n_envs, seed=args.seed)

    if args.resume is not None:
        resume_path = Path(args.resume)
        if not resume_path.is_absolute():
            resume_path = root / resume_path
        if not resume_path.exists():
            raise FileNotFoundError(f"Resume model not found: {resume_path}")
        model = KLAdaptivePPO.load(str(resume_path), env=vec_env, device=args.device)
        model.target_kl = 0.02
        model.ent_coef = 0.001
        model.adaptive_lr_min = 1e-6
        model.adaptive_lr_max = 1e-4
        model.adaptive_lr_factor = 1.5
        model.safe_update_count = 0
        model.safe_updates_for_recovery = 3
        # Continue from the adapted LR instead of resetting to 1e-4
        model._set_optimizer_lr(getattr(model, "adaptive_lr", 1e-4))
        starting_timesteps = int(model.num_timesteps)
    else:
        model = KLAdaptivePPO(
            policy="MlpPolicy",
            env=vec_env,
            policy_kwargs=POLICY_KWARGS,
            learning_rate=1e-4,
            n_steps=n_steps,
            batch_size=batch_size,
            n_epochs=10,
            gamma=0.999,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.001,
            vf_coef=0.5,
            max_grad_norm=0.5,
            target_kl=0.02,
            adaptive_lr_min=1e-6,
            adaptive_lr_max=1e-4,
            adaptive_lr_factor=1.5,
            verbose=1,
            seed=args.seed,
            device=args.device,
        )
        starting_timesteps = 0

    model.set_logger(configure(str(log_dir), ["stdout", "csv", "tensorboard"]))

    callbacks = CallbackList([
        CheckpointCallback(
            save_freq=max(1_000_000 // n_envs, 1),
            save_path=str(checkpoint_dir),
            name_prefix=args.run_name,
        ),
        CriticValueStatsCallback(),
    ])

    print("\n" + "=" * 68)
    print("PPO INDI-NETWORK TRAINING")
    print("=" * 68)
    print(f"Simulation      : {args.sim}"
          + (" (paper Eq. 3 first-order INDI response)" if args.sim == "model"
             else f" (Bebop sim + INDI loop, k_rate={args.k_rate:g}, alloc={args.alloc}, wv={env_wv(args.wv)})"))
    print(f"Additional steps: {total_timesteps:,}")
    print(f"Starting step   : {starting_timesteps:,}")
    print(f"Parallel envs   : {n_envs}")
    print(f"Rollout         : {n_steps} steps per env ({n_steps * n_envs:,} transitions/update)")
    print(f"Batch size      : {batch_size:,}")
    print("Actor           : 17 -> 120 -> 120 -> 120 -> 4  (p, q, r, T commands)")
    print("Critic          : 17 -> 120 -> 120 -> 120 -> 1")
    print(f"Target KL       : {model.target_kl}   Entropy coef: {model.ent_coef}")
    print(f"Model directory : {model_dir}")
    print("=" * 68 + "\n")

    start = time.perf_counter()
    try:
        model.learn(
            total_timesteps=total_timesteps,
            callback=callbacks,
            progress_bar=False,
            reset_num_timesteps=(args.resume is None),
        )
    except KeyboardInterrupt:
        path = model_dir / f"{args.run_name}_interrupted"
        model.save(str(path))
        print(f"\nTraining interrupted. Model saved to: {path}.zip")
        vec_env.close()
        return

    elapsed = time.perf_counter() - start
    final_path = model_dir / f"{args.run_name}_final"
    model.save(str(final_path))
    vec_env.close()

    fps = total_timesteps / elapsed if elapsed > 0 else 0.0
    print("\n" + "=" * 68)
    print("TRAINING COMPLETE")
    print("=" * 68)
    print(f"Elapsed time  : {elapsed / 60.0:.2f} min")
    print(f"Average speed : {fps:.1f} env steps/s")
    print(f"Final model   : {final_path}.zip")
    print(f"SB3 step      : {model.num_timesteps:,}")


if __name__ == "__main__":
    main()
