import gymnasium as gym
env = gym.make("Ant-v4", render_mode="human")  # "human" opens a viewer window
observation, info = env.reset()
for _ in range(1000):  # Run for 1000 steps
    action = env.action_space.sample()  # Random actions for testing
    observation, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        observation, info = env.reset()
env.close()