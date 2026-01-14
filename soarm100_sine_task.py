import mujoco
import mujoco.viewer
import numpy as np
import time

MODEL_PATH = r"C:\Users\ictcafe\Documents\thesis\mujoco_menagerie\trs_so_arm100\scene.xml"

model = mujoco.MjModel.from_xml_path(MODEL_PATH)
data = mujoco.MjData(model)

# All actuated joints (position actuators)
n_act = model.nu
print("Number of actuators:", n_act)

def sample_task_ctrl(t):
    # Simple sine wave for each joint
    amps = 0.3 * np.ones(n_act)
    freqs = 0.2 * np.arange(1, n_act + 1)
    return amps * np.sin(2 * np.pi * freqs * t)

with mujoco.viewer.launch_passive(model, data) as viewer:
    start = time.time()
    while viewer.is_running():
        t = time.time() - start
        data.ctrl[:] = sample_task_ctrl(t)
        mujoco.mj_step(model, data)
        viewer.sync()
