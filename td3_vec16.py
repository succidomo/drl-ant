import os
os.environ["MUJOCO_GL"] = "egl"

import argparse
import random
import time
from collections import deque
from typing import Tuple

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter  # Keep your import (fixed case)
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.utils import set_random_seed

#device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
device = torch.device("cpu")

def make_env(rank: int, seed: int = 0):
    def _init():
        env = gym.make("Ant-v5")
        env.action_space.seed(seed + rank)  # Seed for action_space.sample()
        env.reset(seed=seed + rank)         # Seed the env RNG
        return env
    set_random_seed(seed)
    return _init

class OUNoise:
    def __init__(self, action_dim, mu=0.0, theta=0.15, sigma=0.1):
        self.action_dim = action_dim
        self.mu = mu
        self.theta = theta
        self.sigma = sigma
        self.x_prev = np.zeros(self.action_dim, dtype=np.float32)

    def reset(self):
        self.x_prev = np.zeros(self.action_dim, dtype=np.float32)

    def sample(self):
        noise = np.random.randn(self.action_dim).astype(np.float32)
        dx = self.theta * (self.mu - self.x_prev) + self.sigma * noise
        self.x_prev += dx
        return self.x_prev

class ReplayBuffer:
    def __init__(self, capacity: int):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = zip(*batch)
        return (np.array(state), np.array(action), np.array(reward),
                np.array(next_state), np.array(done))

    def __len__(self):
        return len(self.buffer)


class Actor(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, max_action: float = 1.0):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, action_dim)
        self.max_action = max_action

        # init
        nn.init.orthogonal_(self.fc1.weight, gain=nn.init.calculate_gain('relu'))
        nn.init.zeros_(self.fc1.bias)
        nn.init.orthogonal_(self.fc2.weight, gain=nn.init.calculate_gain('relu'))
        nn.init.zeros_(self.fc2.bias)
        nn.init.uniform_(self.fc3.weight, -3e-3, 3e-3)
        nn.init.uniform_(self.fc3.bias, -3e-3, 3e-3)

    def forward(self, state):
        if state.dim() == 1:
            state = state.unsqueeze(0)
        x = torch.relu(self.fc1(state))
        x = torch.relu(self.fc2(x))
        x = torch.tanh(self.fc3(x)) * self.max_action
        return x



class Critic(nn.Module):
    def __init__(self, state_dim: int, action_dim: int):
        super().__init__()
        
        # Q1
        self.fc1 = nn.Linear(state_dim + action_dim, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, 1)

        # Q2
        self.fc4 = nn.Linear(state_dim + action_dim, 256)
        self.fc5 = nn.Linear(256, 256)
        self.fc6 = nn.Linear(256, 1)

        nn.init.uniform_(self.fc3.weight, -3e-3, 3e-3)
        nn.init.uniform_(self.fc3.bias, -3e-3, 3e-3)
        nn.init.uniform_(self.fc6.weight, -3e-3, 3e-3)
        nn.init.uniform_(self.fc6.bias, -3e-3, 3e-3)



    def forward(self, state, action):
        if state.dim() == 1:
            state = state.unsqueeze(0)
        if action.dim() == 1:
            action = action.unsqueeze(0)

        sa = torch.cat([state, action], 1)

        q1 = torch.relu(self.fc1(sa))
        q1 = torch.relu(self.fc2(q1))
        q1 = self.fc3(q1)

        q2 = torch.relu(self.fc4(sa))
        q2 = torch.relu(self.fc5(q2))
        q2 = self.fc6(q2)
        
        return q1, q2

class TD3Agent():
    def __init__(self, state_dim, action_dim, max_action, args):
        self.gamma = args.gamma
        self.tau = args.tau

        self.policy_noise = args.policy_noise
        self.policy_clip = args.policy_clip

        self.exploration_std_init = args.exploration_std
        self.exploration_std = self.exploration_std_init
        self.min_std = 1e-4
        self.decay = args.exploration_decay
        self.ou_noise = OUNoise(action_dim, mu=0.0,
                theta=0.15,
                sigma=self.exploration_std_init)
        self.ou_noise.reset()

        self.policy_delay = args.policy_delay
        self.batch = args.batch_size
        self.warmup_steps = args.warmup_steps
        self.n_noise_steps = args.noise_steps

        self.actor = Actor(state_dim, action_dim, max_action)
        self.critic = Critic(state_dim, action_dim)

        self.actor_target = Actor(state_dim, action_dim, max_action)
        self.critic_target = Critic(state_dim, action_dim)

        # copy weights
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.critic_target.load_state_dict(self.critic.state_dict())

        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=3e-4)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=3e-4)

        self.actor.to(device)
        self.critic.to(device)
        self.actor_target.to(device)
        self.critic_target.to(device)

        self.max_action = max_action

        self.replay_buffer = ReplayBuffer(args.buffer_size)

    def step(self, state, action, reward, next_state, done, total_steps, writer):

        self.replay_buffer.push(state, action, reward, next_state, done)

        if len(self.replay_buffer) > args.batch_size:
            self.learn(total_steps, writer)
            
            
    def learn(self, total_steps, writer):

        state, action, reward, next_state, done = self.replay_buffer.sample(self.batch)

        state      = torch.FloatTensor(state).to(device)
        action     = torch.FloatTensor(action).to(device)
        reward     = torch.FloatTensor(reward).unsqueeze(1).to(device)   # (B, 1)
        next_state = torch.FloatTensor(next_state).to(device)
        done       = torch.FloatTensor(done).unsqueeze(1).to(device)     # (B, 1)
        
        with torch.no_grad():
            next_action = self.actor_target(next_state)

            noise = torch.randn_like(next_action) * self.policy_noise
            noise = noise.clamp(-self.policy_clip, self.policy_clip)

            next_action = (next_action + noise).clamp(-self.max_action, self.max_action)

            target_q1, target_q2 = self.critic_target(next_state, next_action)
            target_q_min = torch.min(target_q1, target_q2)

            # Bellman backup
            target_q = reward + self.gamma * ( 1 - done) * target_q_min

        current_q1, current_q2 = self.critic(state, action)
        critic_loss = F.mse_loss(current_q1, target_q) + F.mse_loss(current_q2, target_q)
        
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        actor_loss = None  # Define here so we can log even if not updating actor
        if total_steps % self.policy_delay == 0:
            actor_actions = self.actor(state)
            actor_q1, _ = self.critic(state, actor_actions)
            actor_loss = -actor_q1.mean()

            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()

            for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1.0 - self.tau) * target_param.data)

            for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1.0 - self.tau) * target_param.data)

        # Log every update (matches SB3 frequency) — use .item() for scalar
        writer.add_scalar("train/critic_loss", critic_loss.item(), total_steps)
        if actor_loss is not None:
            writer.add_scalar("train/actor_loss", actor_loss.item(), total_steps)



    def act(self, state, env, total_steps):

        # 1) random warmup
        if total_steps < self.warmup_steps:
            action = env.action_space.sample()
            action = action.astype(np.float32)
            return np.clip(action, -self.max_action, self.max_action)
        
        # 2) actor + exploration noise
        state_tensor = torch.from_numpy(state).float().to(device)
        self.actor.eval()
        with torch.no_grad():
            action = self.actor(state_tensor).cpu().data.numpy()

        self.actor.train()

        if total_steps < self.noise_steps:

            ou_step = self.ou_noise.sample()
            action = action + ou_step

        action = action.squeeze(0).astype(np.float32)

        return np.clip(action, -self.max_action, self.max_action)
    

def train(args):
    N_ENVS = 16                                            # ← this is the magic
    vec_env = SubprocVecEnv([make_env(i) for i in range(N_ENVS)])
    # vec_env = DummyVecEnv([make_env(i) for i in range(N_ENVS)])  # use this if Subproc has issues

    state_dim = vec_env.observation_space.shape[0]
    action_dim = vec_env.action_space.shape[0]
    max_action = float(vec_env.action_space.high[0])

    agent = TD3Agent(state_dim, action_dim, max_action, args)
    writer = SummaryWriter(log_dir="./ant_logs/td3_scratch_vec_5")

    episode_rewards = [0.0] * N_ENVS
    episode_lengths = [0] * N_ENVS
    ep_rewards_deque = deque(maxlen=100)
    ep_lengths_deque = deque(maxlen=100)

    total_steps = 0
    states = vec_env.reset()        # shape: (N_ENVS, state_dim)

    while total_steps < args.max_steps:
        total_steps += N_ENVS           # we collect N_ENVS steps at once

        if total_steps < args.warmup_steps:
            actions = [vec_env.action_space.sample() for _ in range(N_ENVS)]
            actions = np.array(actions)
        else:
            states_tensor = torch.FloatTensor(states).to(device)
            agent.actor.eval()
            with torch.no_grad():
                actions = agent.actor(states_tensor).cpu().numpy()
            agent.actor.train()

            if total_steps < args.noise_steps:
                noise = agent.ou_noise.sample()               # one noise vector
                noise = np.stack([noise] * N_ENVS)            # broadcast to all envs
                actions = actions + noise

        actions = np.clip(actions, -agent.max_action, agent.max_action)

        next_states, rewards, dones, infos = vec_env.step(actions)

        # Store transition for each env individually
        for i in range(N_ENVS):
            agent.replay_buffer.push(
                states[i],
                actions[i],
                rewards[i],
                next_states[i],
                dones[i]
            )

            episode_rewards[i] += rewards[i]
            episode_lengths[i] += 1

            if dones[i]:
                ep_rewards_deque.append(episode_rewards[i])
                ep_lengths_deque.append(episode_lengths[i])

                writer.add_scalar("rollout/ep_rew_mean", np.mean(ep_rewards_deque), total_steps)
                writer.add_scalar("rollout/ep_len_mean", np.mean(ep_lengths_deque), total_steps)

                print(f"Step {total_steps//N_ENVS:,}M | Env {i} finished | Ep reward: {episode_rewards[i]:.1f}")

                # Reset OU noise on episode end (per-env is overkill, so we just reset global)
                agent.ou_noise.reset()

                episode_rewards[i] = 0.0
                episode_lengths[i] = 0

        # === LEARNING ===
        if len(agent.replay_buffer) > args.batch_size * 10:   # a bit of warmup for buffer
            for _ in range(N_ENVS // 2):          # roughly keep same update:data ratio as single-env
                agent.learn(total_steps, writer)

        states = next_states

        # Optional: decay exploration (you were doing it per episode → now per ~1000 steps)
        if total_steps % (1000 * N_ENVS) == 0:
            agent.exploration_std = max(agent.min_std,
                                        agent.exploration_std * agent.decay)
            agent.ou_noise.sigma = agent.exploration_std

    writer.close()
    vec_env.close()

        
if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--max-steps", type=int, default=5_000_000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--buffer-size", type=int, default=1_000_000)
    parser.add_argument("--policy-delay", type=int, default=2)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--tau", type=float, default=0.005)
    parser.add_argument("--policy-noise", type=float, default=0.2)
    parser.add_argument("--policy-clip", type=float, default=0.5)
    parser.add_argument("--exploration-std", type=float, default=0.1)
    parser.add_argument("--exploration-decay", type=float, default=0.998)
    parser.add_argument("--warmup-steps", type=int, default=25_000)
    parser.add_argument("--noise-steps", type=int, default=3_000_000)


    args = parser.parse_args()
    train(args)
