import gymnasium as gym
import gym_so100  # registers the envs

env = gym.make("gym_so100/SO100CubeToBin-v0")
obs, info = env.reset()

print("Obs type:", type(obs))
print("Obs keys:", obs.keys())
for k, v in obs.items():
    print(k, type(v), getattr(v, "shape", None))

for _ in range(10):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    print("reward:", reward)
    if terminated or truncated:
        obs, info = env.reset()
env.close()
