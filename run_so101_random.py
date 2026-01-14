import gymnasium as gym
import gym_so100  # registers the SO100/SO101 envs

# SO-101 cube-to-bin task
env = gym.make("gym_so100/SO100CubeToBin-v0", render_mode="human")

num_episodes = 3

for ep in range(num_episodes):
    obs, info = env.reset()
    done = False
    total_reward = 0.0

    while not done:
        action = env.action_space.sample()  # random joint targets
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward

        done = terminated or truncated

    print(f"Episode {ep+1} total reward: {total_reward:.2f}")

env.close()
