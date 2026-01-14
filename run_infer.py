import json
import os
import torch
import gymnasium as gym
import gym_so100  # registers SO100CubeToBin-v0
import torchvision.transforms as T

from huggingface_hub import snapshot_download
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.configs.policies import PreTrainedConfig

# 1) Download full model snapshot locally (cached after first run)
MODEL_ID = "chamborgir/smolvla_stacking_20k"
local_dir = snapshot_download(MODEL_ID)

# 2) Clean config.json: remove unsupported keys like "use_peft"
config_path = os.path.join(local_dir, "config.json")
with open(config_path, "r", encoding="utf-8") as f:
    cfg_dict = json.load(f)

cfg_dict.pop("use_peft", None)

with open(config_path, "w", encoding="utf-8") as f:
    json.dump(cfg_dict, f, indent=2)

# 3) Load config and policy (old LeRobot API, no device_map)
config = PreTrainedConfig.from_pretrained(local_dir)
policy = SmolVLAPolicy.from_pretrained(local_dir, config=config)
policy.eval()

# 4) Create the SO-101 env
env = gym.make("gym_so100/SO100CubeToBin-v0", render_mode="human")
obs, info = env.reset()

task_instruction = "Stack the cubes in the correct order."

resize = T.Resize((256, 256))

for step in range(500):
    pixels = obs["pixels"]
    agent_pos = obs["agent_pos"]

    img = torch.from_numpy(pixels).permute(2, 0, 1).float() / 255.0
    img = resize(img).unsqueeze(0)

    state = torch.from_numpy(agent_pos).unsqueeze(0).float()

    # Choose a token length; 16 is a reasonable guess and can be adjusted if needed.
    token_len = 16
    lang_tokens = torch.zeros((1, token_len), dtype=torch.long)
    lang_attention_mask = torch.ones((1, token_len), dtype=torch.long)

    smolvla_obs = {
        "observation.images.camera1": img,
        "observation.images.camera2": img,
        "observation.images.camera3": img,
        "observation.state": state,
        "proprio": state,
        "text": [task_instruction],
        "observation.language.tokens": lang_tokens,
        "observation.language.attention_mask": lang_attention_mask,
    }

    with torch.no_grad():
        actions = policy(smolvla_obs)

    if actions.dim() == 3:
        action = actions[:, 0].squeeze(0).cpu().numpy()
    else:
        action = actions.squeeze(0).cpu().numpy()

    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        obs, info = env.reset()
