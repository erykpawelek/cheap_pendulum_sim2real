import argparse
import csv
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

import simulation.envs  # noqa: F401  (registers FurutaPendulum-v0)

ENV_ID = "FurutaPendulum-v0"
LATEST_DIR = Path("models")        # latest training run (written by training_sb_PPO.py)
RUNS_DIR = Path("training/logs")   # archived runs, one <YYYY-MM-DD_HH-MM-SS> folder each

BALANCE_ANGLE_TOL = 0.20  # rad from upright (~11.5 deg)
BALANCE_VEL_TOL = 1.0     # rad/s max pendulum speed to count as "settled"
SETTLE_SECONDS = 1.0      # must hold upright this long to count as success

COLUMNS = [
    "episode", "success", "stalled", "return", "settling_time_s",
    "upright_ratio_pct", "rmse_total_rad", "rmse_dynamic_rad",
    "rmse_balanced_rad", "iae_total_rad_s", "control_effort",
]


# ---- CLI --------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Evaluate trained PPO controller on FurutaPendulum-v0.")
    p.add_argument("--episodes", type=int, default=100,
                   help="Number of episodes (ignored with --infinite).")
    p.add_argument("--render", action="store_true", help="Real-time 3D MuJoCo visualization.")
    p.add_argument("--infinite", action="store_true",
                   help="Run without episode limit (forces --render).")
    p.add_argument("--no-metrics", action="store_true",
                   help="Skip metric calculation, summary table and CSV.")
    p.add_argument("--top-start-prob", type=float, default=0.0,
                   help="Probability of starting near upright. Default 0 = realistic start "
                        "(hanging at rest, sometimes random angle).")
    p.add_argument("--run", type=str, default=None,
                   help="Archived run folder name in training/logs/ (e.g. 2026-11-28_16-32-10). "
                        "Default: latest model in models/.")
    p.add_argument("--csv-dir", type=str, default="training/logs",
                   help="Directory for the evaluation CSV.")
    p.add_argument("--delay-steps", type=int, default=0,
                   help="Delay the action reaching the motor by N control samples "
                        "(1 sample = 1 control period = 20 ms at 50 Hz).")
    args = p.parse_args()
    if args.infinite:
        args.render = True
    if args.delay_steps < 0:
        p.error("--delay-steps must be >= 0")
    return args


# ---- Setup ------------------------------------------------------------------
def load_policy(render, run, top_start_prob):
    """Builds the normalized vec env and loads the PPO policy (frozen stats).

    Returns (env, model, model_path).
    """
    model_dir = RUNS_DIR / run if run else LATEST_DIR
    model_path = model_dir / "ppo_furuta_pendulum"
    stats_path = model_dir / "vec_normalize.pkl"
    for f in (model_path.with_suffix(".zip"), stats_path):
        if not f.exists():
            raise FileNotFoundError(f"'{f}' not found. Train the model first or check --run.")

    # Env-internal delay is off: evaluation delay is set explicitly by --delay-steps
    env = DummyVecEnv([lambda: gym.make(ENV_ID, render_mode="human" if render else None,
                                        action_delay=0, top_start_prob=top_start_prob)])
    env = VecNormalize.load(str(stats_path), env)
    env.training = False
    env.norm_reward = False
    return env, PPO.load(str(model_path), env=env, device="cpu"), model_path


def warmup_window(env, frames):
    """Pumps OS window events without stepping physics to prevent initial visual stutter."""
    for _ in range(frames):
        env.render()
        time.sleep(1.0 / 60.0)


# ---- One episode ------------------------------------------------------------
def run_episode(env, model, obs, dt, delay_steps, render, collect):
    """Runs one episode, returns (metrics dict | None, next obs).

    Delay model: the action computed at sample k reaches the motor at sample k + delay_steps.
    The motor holds zero velocity command until the first delayed action arrives.
    """
    pending = deque([np.zeros((1, 1), np.float32)] * delay_steps)  # actions "in flight"
    min_settled = int(SETTLE_SECONDS / dt)

    steps = settled_streak = upright_steps = 0
    settling_step = None
    stalled = False
    ret = iae = effort = 0.0
    errs, dyn_errs, bal_errs = [], [], []

    done = [False]
    while not done[0]:
        t0 = time.perf_counter()

        action, _ = model.predict(obs, deterministic=True)
        pending.append(action)
        applied = pending.popleft()  # with delay_steps=0 this is the action just computed
        obs, reward, done, info = env.step(applied)

        if collect:
            # Metrics use the ideal state, not the noisy encoder reading the policy sees
            sin_th, cos_th, pend_vel = env.envs[0].unwrapped._get_obs()[:3]
            err = abs(np.arctan2(sin_th, -cos_th))  # deviation from upright pi, [0, pi]
            u = float(np.ravel(applied)[0])

            steps += 1
            ret += float(reward[0])
            errs.append(err ** 2)
            iae += err * dt
            effort += u ** 2 * dt

            if err < BALANCE_ANGLE_TOL:
                upright_steps += 1
                bal_errs.append(err ** 2)
            else:
                dyn_errs.append(err ** 2)

            if err < BALANCE_ANGLE_TOL and abs(pend_vel) < BALANCE_VEL_TOL:
                settled_streak += 1
                if settled_streak >= min_settled and settling_step is None:
                    settling_step = steps - min_settled + 1
            else:
                settled_streak = 0

            # Stall flag, or early termination before the time limit
            if info[0].get("stalled", False) or (done[0] and not info[0].get("TimeLimit.truncated", False)):
                stalled = True

        if render:  # real-time sync
            time.sleep(max(0.0, dt - (time.perf_counter() - t0)))

    obs = env.reset()
    if not collect or steps == 0:
        return None, obs

    settle_time = settling_step * dt if settling_step is not None else float("nan")
    return {
        "success": int(settling_step is not None and not stalled),
        "stalled": int(stalled),
        "return": ret,
        "settling_time_s": settle_time,
        "upright_ratio_pct": 100.0 * upright_steps / steps,
        "rmse_total_rad": float(np.sqrt(np.mean(errs))),
        "rmse_dynamic_rad": float(np.sqrt(np.mean(dyn_errs))) if dyn_errs else 0.0,
        "rmse_balanced_rad": float(np.sqrt(np.mean(bal_errs))) if bal_errs else np.pi,
        "iae_total_rad_s": iae,
        "control_effort": effort,
    }, obs


# ---- Reporting --------------------------------------------------------------
def mean_std(rows, key):
    """Mean/std of a column, ignoring NaN (settling time exists only for successes)."""
    v = np.array([r[key] for r in rows], dtype=float)
    v = v[~np.isnan(v)]
    return (v.mean(), v.std()) if v.size else (float("nan"), float("nan"))


def print_report(rows, wall_elapsed, delay_steps, dt):
    n = len(rows)
    m = lambda k: mean_std(rows, k)  # noqa: E731
    ret_m, ret_s = m("return")
    ts_m, ts_s = m("settling_time_s")

    print("\n" + "=" * 65)
    print(f" FURUTA PENDULUM BENCHMARK REPORT ({n} EPISODES in {wall_elapsed:.2f}s)")
    print(f" Action delay: {delay_steps} sample(s) = {delay_steps * dt * 1000:.0f} ms")
    print("=" * 65)
    print(f" Success Rate (Settled >= 1s) : {100.0 * sum(r['success'] for r in rows) / n:6.1f} %")
    print(f" Stepper Motor Stall Rate     : {100.0 * sum(r['stalled'] for r in rows) / n:6.1f} %")
    print(f" Mean Episode Return          : {ret_m:6.2f} +/- {ret_s:.2f}")
    print("-" * 65)
    print(" 1. DYNAMIC PHASE (SWING-UP):")
    print(f"    Settling Time (T_s)       : {ts_m:6.2f} s   +/- {ts_s:.2f} s")
    print(f"    Dynamic Phase RMSE        : {m('rmse_dynamic_rad')[0]:6.3f} rad")
    print("-" * 65)
    print(" 2. FULL EPISODE & STABILIZATION:")
    print(f"    Time Spent Upright (<11°) : {m('upright_ratio_pct')[0]:6.1f} %")
    print(f"    Whole-Episode Angle RMSE  : {m('rmse_total_rad')[0]:6.3f} rad")
    print(f"    Balanced Zone Angle RMSE  : {m('rmse_balanced_rad')[0]:6.3f} rad")
    print(f"    Integral Abs Error (IAE)  : {m('iae_total_rad_s')[0]:6.2f} rad*s")
    print(f"    Control Effort (int u^2)  : {m('control_effort')[0]:6.2f} (rad/s)^2*s")
    print("=" * 65)


def save_csv(rows, csv_dir, delay_steps):
    """Writes per-episode rows plus MEAN and STD rows to a timestamped CSV."""
    out_dir = Path(csv_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = out_dir / f"eval_metrics_delay{delay_steps}_{stamp}.csv"

    n = len(rows)
    fmt = lambda x: "NaN" if np.isnan(x) else f"{x:.4f}"  # noqa: E731
    stat = {"MEAN": lambda k: fmt(mean_std(rows, k)[0]), "STD": lambda k: fmt(mean_std(rows, k)[1])}

    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for i, r in enumerate(rows, 1):
            w.writerow({"episode": i, **{k: (fmt(r[k]) if isinstance(r[k], float) else r[k])
                                         for k in COLUMNS[1:]}})
        for label, fn in stat.items():
            row = {"episode": label, **{k: fn(k) for k in COLUMNS[3:]}}
            row["success"] = f"{100.0 * sum(r['success'] for r in rows) / n:.2f}%" if label == "MEAN" else "-"
            row["stalled"] = f"{100.0 * sum(r['stalled'] for r in rows) / n:.2f}%" if label == "MEAN" else "-"
            w.writerow(row)
    return path


# ---- Main -------------------------------------------------------------------
def main():
    args = parse_args()
    collect = not args.no_metrics

    env, model, model_path = load_policy(args.render, args.run, args.top_start_prob)
    u = env.envs[0].unwrapped
    dt = u.model.opt.timestep * u.frame_skip  # control period: 0.5 ms * 40 = 20 ms
    print(f"Loaded '{model_path}.zip' | dt = {dt}s | Render: {args.render} | "
          f"Infinite: {args.infinite} | Delay: {args.delay_steps} sample(s)")

    obs = env.reset()
    if args.render:
        print("Warming up OpenGL window...")
        warmup_window(env, 60)

    rows = []
    ep = 0
    wall_start = time.perf_counter()
    try:
        while args.infinite or ep < args.episodes:
            metrics, obs = run_episode(env, model, obs, dt, args.delay_steps, args.render, collect)
            ep += 1
            if metrics:
                rows.append(metrics)
                if args.render or ep % 10 == 0 or ep == args.episodes:
                    ts = metrics["settling_time_s"]
                    print(f"Ep {ep:3d} | Return: {metrics['return']:7.1f} | "
                          f"Swing-Up Time: {'N/A' if np.isnan(ts) else f'{ts:.2f}s':>6} | "
                          f"Upright: {metrics['upright_ratio_pct']:5.1f}% | "
                          f"RMSE: {metrics['rmse_total_rad']:.3f} rad | "
                          f"Stalled: {bool(metrics['stalled'])}")
            if args.render:
                warmup_window(env, 25)
    except KeyboardInterrupt:
        print("\nEvaluation interrupted by user.")
    finally:
        env.close()

    if rows:
        print_report(rows, time.perf_counter() - wall_start, args.delay_steps, dt)
        print(f"Saved evaluation metrics to CSV: '{save_csv(rows, args.csv_dir, args.delay_steps)}'")


if __name__ == "__main__":
    main()
