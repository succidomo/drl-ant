import os
os.environ["MUJOCO_GL"] = "egl"

import gymnasium as gym
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import EvalCallback, StopTrainingOnRewardThreshold
import torch as th

if __name__ == '__main__':
    th.set_num_threads(os.cpu_count())
    os.environ["OMP_NUM_THREADS"] = str(os.cpu_count())
    os.environ["MKL_NUM_THREADS"] = str(os.cpu_count())

    N_ENVS = 16

    env = make_vec_env("Ant-v5", n_envs=N_ENVS, vec_env_cls=SubprocVecEnv)

    # Early stopping when we reliably hit ≥7500 reward
    stop_callback = StopTrainingOnRewardThreshold(reward_threshold=7500, verbose=1)
    eval_callback = EvalCallback(env,
                                 best_model_save_path="./ant_logs/",
                                 log_path="./ant_logs/",
                                 eval_freq=10000,
                                 deterministic=True,
                                 render=False,
                                 callback_on_new_best=stop_callback)

    model = SAC(
        "MlpPolicy",
        env,
        verbose=1,
        tensorboard_log="./ant_logs/",
        learning_rate=3e-4,
        buffer_size=1_000_000,
        batch_size=512,
        tau=0.01,
        gamma=0.99,
        train_freq=1,
        gradient_steps=4,
        ent_coef='auto',
        target_entropy='auto',
        use_sde=False,
        device="cpu"
        # ← NO callback here anymore
    )

    print(f"Launching SAC with {N_ENVS} parallel Ants on {os.cpu_count()} cores — nuclear mode engaged")

    # ← callback goes in learn(), not in the constructor
    model.learn(total_timesteps=5_000_000, log_interval=10, callback=eval_callback)

    model.save("sac_ant_final")
    print("Training finished — ant is now god-tier")