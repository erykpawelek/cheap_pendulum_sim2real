import shutil
import time
import gymnasium as gym
from datetime import datetime
from pathlib import Path
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from torch import nn

# Import package to trigger Gymnasium environment registration
import simulation.envs


TOTAL_TIMESTEPS = 1_500_000
ACTION_DELAY = 1           # fixed action delay in control samples (1 sample = 20 ms)
TOP_START_P0 = 0.5         # share of episodes starting near upright at the beginning
TOP_START_P1 = 0.15        # ... and after the anneal (kept > 0 to keep practicing the catch)
ANNEAL_STEPS = 500_000     # linear decay length in timesteps
EVAL_FREQ = 25_000         # evaluate the policy every N timesteps (summed over all envs)
EVAL_EPISODES = 5          # deterministic episodes per evaluation


class TopStartCurriculum(BaseCallback):
    """Linearly lowers the near-upright start probability so training moves to swing-up."""

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> None:
        frac = min(1.0, self.num_timesteps / ANNEAL_STEPS)
        p = TOP_START_P0 + frac * (TOP_START_P1 - TOP_START_P0)
        self.training_env.env_method("set_top_start_prob", p)
        self.logger.record("curriculum/top_start_prob", p)


class TerminationStats(BaseCallback):
    """Logs why episodes end (stepper stall, arm limit, time limit) to TensorBoard.

    Episode length below 1000 means a termination; these fractions say which kind.
    """

    def __init__(self):
        super().__init__()
        self._reset_counts()

    def _reset_counts(self):
        self.counts = {"stalled": 0, "arm_limit": 0, "time_limit": 0}

    def _on_step(self) -> bool:
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if not done:
                continue
            if info.get("stalled"):
                self.counts["stalled"] += 1
            elif info.get("arm_limit_hit"):
                self.counts["arm_limit"] += 1
            else:
                self.counts["time_limit"] += 1
        return True

    def _on_rollout_end(self) -> None:
        total = sum(self.counts.values())
        if total:
            for name, n in self.counts.items():
                self.logger.record(f"episode_end/{name}_frac", n / total)
        self._reset_counts()


class SaveNormStats(BaseCallback):
    """Saves VecNormalize stats whenever EvalCallback finds a new best model.

    best_model.zip is useless without the observation statistics it was trained with.
    """

    def __init__(self, path):
        super().__init__()
        self.path = path

    def _on_step(self) -> bool:
        self.model.get_vec_normalize_env().save(self.path)
        return True


def linear_schedule(initial_value: float, final_value: float = 5e-5):
    """
    Linearly decays the learning rate from initial_value to final_value
    as progress_remaining goes from 1.0 to 0.0.
    """
    def func(progress_remaining: float) -> float:
        return final_value + progress_remaining * (initial_value - final_value)

    return func


def main():

    env_id = "FurutaPendulum-v0"

    # Timestamped directory in training/logs/ to preserve historical training runs
    date = datetime.now()
    folder_name = date.strftime("%Y-%m-%d_%H-%M-%S")
    log_dir = Path("training/logs") / folder_name
    log_dir.mkdir(parents=True, exist_ok=True)
    log_model_path = str(log_dir / "ppo_furuta_pendulum")
    log_stats_path = str(log_dir / "vec_normalize.pkl")

    # Root-level models/ directory (sibling to training/) storing the BEST artifacts
    # under fixed filenames for convenient evaluation and ONNX export
    models_dir = Path("models")
    models_dir.mkdir(parents=True, exist_ok=True)
    latest_model_path = str(models_dir / "ppo_furuta_pendulum")
    latest_stats_path = str(models_dir / "vec_normalize.pkl")

    print("Initializing Furuta pendulum environment for compliance check...")
    raw_env = gym.make(env_id)
    check_env(raw_env, warn=True)
    raw_env.close()
    print("Environment check passed successfully!")

    # Create 4 parallel environments to collect diverse trajectories simultaneously
    vec_env = make_vec_env(
        env_id, n_envs=4, seed=42, vec_env_cls=DummyVecEnv,
        env_kwargs=dict(action_delay=ACTION_DELAY, top_start_prob=TOP_START_P0),
    )

    # Normalize observations only; keep the [0.0, 1.0] reward scale untouched
    # gamma=0.995 matches PPO's 4-second effective planning horizon at 50 Hz
    vec_env = VecNormalize(
        vec_env,
        norm_obs=True,
        norm_reward=False,
        clip_obs=10.0,
        gamma=0.995,
    )

    # Separate evaluation env: deterministic policy, real start (hanging at rest), frozen stats.
    # EvalCallback copies the training normalization stats into it before every evaluation.
    eval_vec_env = VecNormalize(
        make_vec_env(env_id, n_envs=1, seed=123, vec_env_cls=DummyVecEnv,
                     env_kwargs=dict(action_delay=ACTION_DELAY, top_start_prob=0.0)),
        training=False, norm_obs=True, norm_reward=False, clip_obs=10.0,
    )
    best_stats_path = str(log_dir / "vec_normalize_best.pkl")
    eval_callback = EvalCallback(
        eval_vec_env,
        n_eval_episodes=EVAL_EPISODES,
        eval_freq=EVAL_FREQ // 4,  # counted in calls per env; 4 training envs
        deterministic=True,
        best_model_save_path=str(log_dir),  # writes best_model.zip
        callback_on_new_best=SaveNormStats(best_stats_path),
    )

    # Define custom MLP architecture: 2 hidden layers of 128 neurons each
    policy_kwargs = dict(
        activation_fn=nn.ReLU,
        net_arch=dict(pi=[128, 128, 128, 128, 128],
                       vf=[128, 128])
    )

    # Initialize PPO with KL safeguard, moderate epochs, and standard Gaussian exploration
    model = PPO(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=linear_schedule(initial_value=3e-4, final_value=5e-5),
        n_steps=1024,
        batch_size=128,
        n_epochs=5,
        gamma=0.995,
        gae_lambda=0.95,
        clip_range=0.2,
        target_kl=0.02,
        policy_kwargs=policy_kwargs,
        verbose=1,
        tensorboard_log=str(log_dir / "tb"),
        seed=42,
        device="cpu",
    )

    print("Starting PPO training process...")
    model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=[TopStartCurriculum(), TerminationStats(), eval_callback])
    print("Training finished successfully!")

    # Save archived copy to timestamped training/logs/ folder
    model.save(log_model_path)
    vec_env.save(log_stats_path)

    # Best model (by deterministic eval reward) goes to the root models/ folder for testing and
    # ONNX conversion. The last model stays only in the timestamped log folder above.
    best_model_file = log_dir / "best_model.zip"
    if best_model_file.exists():
        shutil.copy(best_model_file, latest_model_path + ".zip")
        shutil.copy(best_stats_path, latest_stats_path)
    else:  # no evaluation ran (very short training): fall back to the last model
        model.save(latest_model_path)
        vec_env.save(latest_stats_path)
    vec_env.close()
    eval_vec_env.close()

    print(f"Archived model to '{log_model_path}.zip' and stats to '{log_stats_path}'.")
    print(f"Best model and its stats copied to '{models_dir}/'.")

    # --- Visual Evaluation ---
    print("\nRunning visual evaluation of the trained PPO policy...")
    eval_env = DummyVecEnv([lambda: gym.make(
        env_id, render_mode="human", action_delay=ACTION_DELAY, top_start_prob=0.0)])

    # Load observation scaling statistics from models/ and freeze them
    eval_env = VecNormalize.load(latest_stats_path, eval_env)
    eval_env.training = False
    eval_env.norm_reward = False

    model = PPO.load(latest_model_path, device="cpu")  # the best model, matching the stats
    obs = eval_env.reset()
    # Run 1000 steps at 50 Hz (20 seconds of real-time visualization)
    for _ in range(1000):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, info = eval_env.step(action)
        time.sleep(0.02)
        if done[0]:
            obs = eval_env.reset()

    eval_env.close()
    print("Evaluation completed.")


if __name__ == "__main__":
    main()