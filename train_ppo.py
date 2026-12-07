"""Train PPO on the custom quadrotor racing environment.

Recommended first run (smoke test):
    python train_ppo.py --smoke

Longer run example:
    python train_ppo.py --timesteps 1000000

The paper used 100 parallel drones, gamma=0.999, 12 s episodes, and
100,000,000 total environment timesteps. Start small and benchmark first.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import torch as th
from stable_baselines3 import PPO


class KLAdaptivePPO(PPO):
    """PPO with checkpoint-safe KL-adaptive learning rate.

    SB3 target_kl early stopping remains unchanged. The LR is reduced whenever
    a PPO update is cut short by target-KL early stopping (or the logged mean KL
    exceeds target_kl). It is increased conservatively only after a full PPO
    update with mean KL below half the target.
    """

    def __init__(
        self,
        *args,
        adaptive_lr_min=1e-6,
        adaptive_lr_max=1e-4,
        adaptive_lr_factor=1.5,
        **kwargs,
    ):
        self.adaptive_lr_min = float(adaptive_lr_min)
        self.adaptive_lr_max = float(adaptive_lr_max)
        self.adaptive_lr_factor = float(adaptive_lr_factor)
        super().__init__(*args, **kwargs)
        self.adaptive_lr = float(self.learning_rate)
        self.last_kl_early_stop = False
        self.safe_update_count = 0
        self.safe_updates_for_recovery = 3

    def _set_optimizer_lr(self, lr):
        """Set adaptive LR using only serializable numeric model state."""
        self.adaptive_lr = float(
            max(self.adaptive_lr_min, min(self.adaptive_lr_max, float(lr)))
        )
        self.learning_rate = self.adaptive_lr
        for group in self.policy.optimizer.param_groups:
            group["lr"] = self.adaptive_lr

    def _update_learning_rate(self, optimizers):
        """Override SB3 schedule update so it cannot reset the adaptive LR."""
        if not isinstance(optimizers, list):
            optimizers = [optimizers]
        for optimizer in optimizers:
            for group in optimizer.param_groups:
                group["lr"] = self.adaptive_lr
        self.logger.record("train/learning_rate", self.adaptive_lr)

    def train(self):
        # Start this PPO update at the currently adapted LR.
        self._set_optimizer_lr(self.adaptive_lr)
        updates_before = int(self._n_updates)

        # Keep SB3 2.9.0 PPO optimization and target-KL stopping unchanged.
        super().train()

        epochs_completed = int(self._n_updates) - updates_before
        early_stopped = epochs_completed < int(self.n_epochs)
        self.last_kl_early_stop = bool(early_stopped)

        # SB3 logs the mean KL from the final epoch attempted in this update.
        kl = None
        name_to_value = getattr(self.logger, "name_to_value", {})
        if "train/approx_kl" in name_to_value:
            kl = float(name_to_value["train/approx_kl"])

        old_lr = self.adaptive_lr
        new_lr = old_lr
        if self.target_kl is not None:
            # Unsafe update: reduce LR immediately and reset recovery counter.
            # A shortened PPO update means SB3 observed a minibatch KL above
            # 1.5 * target_kl. React even if the logged mean KL hides the spike.
            if early_stopped or (kl is not None and kl > self.target_kl):
                new_lr = old_lr / self.adaptive_lr_factor
                self.safe_update_count = 0
            # Calm full update: require several consecutive safe updates before
            # increasing LR again. This adds hysteresis to LR recovery.
            elif (
                kl is not None
                and kl < 0.5 * self.target_kl
                and epochs_completed == self.n_epochs
            ):
                self.safe_update_count += 1
                if self.safe_update_count >= self.safe_updates_for_recovery:
                    new_lr = old_lr * self.adaptive_lr_factor
                    self.safe_update_count = 0
            else:
                self.safe_update_count = 0

        self._set_optimizer_lr(new_lr)

        self.logger.record("train/adaptive_lr", self.adaptive_lr)
        self.logger.record("train/kl_early_stop", float(early_stopped))
        self.logger.record("train/epochs_completed", epochs_completed)
        self.logger.record("train/safe_update_count", self.safe_update_count)
        if kl is not None:
            self.logger.record("train/adaptive_kl", kl)

        kl_text = f"{kl:.5f}" if kl is not None else "n/a"
        print(
            f"[Progress] {self.num_timesteps:,} steps | "
            f"LR={self.adaptive_lr:.2e} | "
            f"KL={kl_text} | "
            f"epochs={epochs_completed}/{self.n_epochs} | "
            f"safe={self.safe_update_count}/{self.safe_updates_for_recovery}"
        )

from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.logger import configure


class CriticValueStatsCallback(BaseCallback):
    """Log mean/std/min/max critic V(s) over the latest rollout observations."""

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> None:
        rollout_buffer = self.model.rollout_buffer
        obs = rollout_buffer.observations.reshape((-1,) + self.model.observation_space.shape)
        obs_tensor = th.as_tensor(obs, device=self.model.device)
        with th.no_grad():
            values = self.model.policy.predict_values(obs_tensor).flatten()
        self.logger.record("critic/value_mean", float(values.mean().cpu()))
        self.logger.record("critic/value_std", float(values.std(unbiased=False).cpu()))
        self.logger.record("critic/value_min", float(values.min().cpu()))
        self.logger.record("critic/value_max", float(values.max().cpu()))

from quad_env import QuadrotorRacingEnv


# Paper-aligned policy architecture: three 120-unit ReLU hidden layers.
POLICY_KWARGS = dict(
    activation_fn=th.nn.ReLU,
    net_arch=dict(
        pi=[120, 120, 120],  # actor:  24 -> 120 -> 120 -> 120 -> 4
        vf=[120, 120, 120],  # critic: 24 -> 120 -> 120 -> 120 -> 1
    ),
)


def make_env():
    """Create one monitored copy of the racing environment."""
    return Monitor(QuadrotorRacingEnv())


def parse_args():
    parser = argparse.ArgumentParser(description="Train PPO on QuadrotorRacingEnv")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run a short 20,000-timestep test before committing to long training.",
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=1_000_000,
        help="Total environment timesteps (default: 1,000,000).",
    )
    parser.add_argument(
        "--n-envs",
        type=int,
        default=1,
        help="Number of parallel environment copies (default: 1).",
    )
    parser.add_argument(
        "--reference",
        action="store_true",
        help=(
            "Use the reference PPO rollout settings: 100 envs, n_steps=1000, "
            "batch_size=5000, n_epochs=10, gamma=0.999."
        ),
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="cpu",
        help="SB3 recommends CPU for small MLP PPO policies; use cuda to benchmark if desired.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default="quad_e2e_ppo",
        help="Name used for logs and saved models.",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Resume training from an existing SB3 PPO .zip model. "
             "The --timesteps value is treated as ADDITIONAL training timesteps.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Reference mode follows the historical TU Delft PPO rollout configuration.
    # One reference rollout contains 100 envs * 1000 steps = 100,000 transitions.
    if args.reference:
        n_envs = 100
        n_steps = 1000
        batch_size = 5000
        total_timesteps = 100_000 if args.smoke else args.timesteps
    else:
        n_envs = args.n_envs
        n_steps = 2048
        batch_size = 64
        total_timesteps = 20_000 if args.smoke else args.timesteps

    root = Path(__file__).resolve().parent
    model_dir = root / "models" / args.run_name
    log_dir = root / "logs" / args.run_name
    checkpoint_dir = model_dir / "checkpoints"

    model_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # SB3 vectorized environment. Start with one environment for the smoke test.
    # n_steps is per environment; rollout size = n_steps * n_envs.
    vec_env = make_vec_env(
        make_env,
        n_envs=n_envs,
        seed=args.seed,
    )

    # PPO settings:
    # - gamma=0.999 matches the paper.
    # - Other PPO optimization settings below use standard SB3 values unless
    #   explicitly specified by the paper.
    # - n_steps=2048 means each environment contributes 2048 transitions
    #   before an actor/critic update.
    if args.resume is not None:
        resume_path = Path(args.resume)
        if not resume_path.is_absolute():
            resume_path = root / resume_path
        if not resume_path.exists():
            raise FileNotFoundError(f"Resume model not found: {resume_path}")

        model = KLAdaptivePPO.load(
            str(resume_path),
            env=vec_env,
            device=args.device,
        )

        # Stabilized PPO settings for continued training.
        model.target_kl = 0.02
        model.ent_coef = 0.001
        model.adaptive_lr_min = 1e-6
        model.adaptive_lr_max = 1e-4
        model.adaptive_lr_factor = 1.5
        model.adaptive_lr = 1e-4
        model.safe_update_count = 0
        model.safe_updates_for_recovery = 3
        model._set_optimizer_lr(1e-4)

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

    # Persist SB3 metrics to both CSV and TensorBoard.
    # On resume, this run creates a new log segment beginning at starting_timesteps.
    sb3_logger = configure(str(log_dir), ["stdout", "csv", "tensorboard"])
    model.set_logger(sb3_logger)

    # Save periodically. save_freq counts callback calls, so divide by n_envs
    # to keep the checkpoint interval approximately in environment timesteps.
    checkpoint_callback = CheckpointCallback(
        save_freq=max(1_000_000 // n_envs, 1),
        save_path=str(checkpoint_dir),
        name_prefix=args.run_name,
        save_replay_buffer=False,
        save_vecnormalize=False,
    )

    critic_stats_callback = CriticValueStatsCallback()
    callbacks = CallbackList([checkpoint_callback, critic_stats_callback])

    print("\n" + "=" * 68)
    print("PPO QUADROTOR TRAINING")
    print("=" * 68)
    print(f"Additional steps: {total_timesteps:,}")
    print(f"Starting step   : {starting_timesteps:,}")
    print(f"Expected final  : {starting_timesteps + total_timesteps:,}")
    print(f"Resume model    : {args.resume if args.resume else 'None (new model)' }")
    print(f"Parallel envs   : {n_envs}")
    print(f"Episode limit   : 12 s / 1200 environment steps")
    print(f"Rollout         : {n_steps} steps per env ({n_steps * n_envs:,} transitions/update)")
    print(f"Batch size      : {batch_size:,}")
    print(f"PPO mode        : {'reference' if args.reference else 'standard/smoke'}")
    print("Actor           : 24 -> 120 -> 120 -> 120 -> 4")
    print("Critic          : 24 -> 120 -> 120 -> 120 -> 1")
    print("Activation      : ReLU")
    print("Gamma           : 0.999")
    print(f"Learning rate   : {model.learning_rate}")
    print(f"Adaptive LR     : [{model.adaptive_lr_min:g}, {model.adaptive_lr_max:g}], factor={model.adaptive_lr_factor:g}")
    print(f"Target KL       : {model.target_kl}")
    print(f"Entropy coef.   : {model.ent_coef}")
    print(f"Device          : {args.device}")
    print(f"Model directory : {model_dir}")
    print(f"CSV log         : {log_dir / 'progress.csv'}")
    print(f"TensorBoard dir : {log_dir}")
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
        interrupted_path = model_dir / f"{args.run_name}_interrupted"
        model.save(str(interrupted_path))
        print(f"\nTraining interrupted. Model saved to: {interrupted_path}.zip")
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
    print(f"Elapsed time     : {elapsed / 60.0:.2f} min")
    print(f"Average speed    : {fps:.1f} env steps/s")
    print(f"Final model      : {final_path}.zip")
    print(f"SB3 final step   : {model.num_timesteps:,}")

    if fps > 0:
        paper_steps = 100_000_000
        est_hours = paper_steps / fps / 3600.0
        print(f"100M-step estimate at this measured speed: {est_hours:.1f} h")
        print("(Only a rough estimate; parallel-env scaling and PPO update cost can change it.)")


if __name__ == "__main__":
    main()
