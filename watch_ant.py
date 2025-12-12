import gymnasium as gym
from stable_baselines3 import SAC

# Load your trained model
model = SAC.load("sac_ant_final.zip")   # or full path if needed

# Create the env with human rendering
env = gym.make("Ant-v5", render_mode="human")

print("Starting visualization — your trained ant is about to show off!")
print("Close the window to stop.")

while True:   # Runs forever until you close the window
    obs, info = env.reset()
    terminated = False
    truncated = False
    total_reward = 0

    while not (terminated or truncated):
        action, _states = model.predict(obs, deterministic=True)  # Best (greedy) actions
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        env.render()   # Shows the window

    print(f"Episode finished — total reward: {total_reward:.1f}")