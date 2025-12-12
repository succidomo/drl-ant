import gymnasium as gym
from stable_baselines3 import SAC
import imageio
import numpy as np

# Load your trained model
model = SAC.load("sac_ant_final.zip")

# Perfect tracking camera
env = gym.make("Ant-v5", render_mode="rgb_array", camera_name="track")

print("Recording SLOW-MOTION glory shot...")
print("This version duplicates every frame 4x → beautiful 4x slow-mo at 30 fps")

frames = []
obs, info = env.reset(seed=42)  # same cool seed
terminated = False
truncated = False

raw_frames = []  # store original frames first

while len(raw_frames) < 300:  # ~10 seconds real-time → ~40 seconds slow-mo
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    
    frame = env.render()
    raw_frames.append(frame)
    
    if terminated or truncated:
        break

env.close()

# === 4x slow-motion magic ===
slow_frames = []
for f in raw_frames:
    for _ in range(3):   # duplicate each frame 4 times → 4x slower motion
        slow_frames.append(f)

# Save at normal 30 fps → feels like perfect cinematic slow-mo
imageio.mimsave('ant_slowmo_showoff.gif', slow_frames, fps=30, loop=0)

print(f"Done! Saved ant_slowmo_showoff.gif ({len(slow_frames)} frames, ~{len(slow_frames)/30:.1f}s)")
print("This will look ABSOLUTELY cinematic on LinkedIn — smooth, dramatic, professional gallop")