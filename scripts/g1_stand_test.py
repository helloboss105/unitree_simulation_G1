
import mujoco
import mujoco.viewer
import numpy as np
from pathlib import Path

MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "mujoco_menagerie/unitree_g1/scene.xml"
)

# Load model
model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
data = mujoco.MjData(model)

# Load standing keyframe
key_id = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_KEY,
    "stand"
)

if key_id < 0:
    raise RuntimeError("Stand keyframe not found")

mujoco.mj_resetDataKeyframe(
    model, data, key_id
)

# Hold the standing actuator targets
data.ctrl[:] = model.key_ctrl[key_id]

mujoco.mj_forward(model, data)

# Find pelvis
pelvis_id = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_BODY,
    "pelvis"
)

print("Standing simulation started")
print("Initial pelvis height:", data.xpos[pelvis_id][2])
print("Initial upright value:",
      data.xmat[pelvis_id].reshape(3, 3)[2, 2])

# Launch viewer
with mujoco.viewer.launch_passive(
    model, data
) as viewer:

    while viewer.is_running():

        # Keep standing actuator targets
        data.ctrl[:] = model.key_ctrl[key_id]

        # Advance physics
        for _ in range(5):
            mujoco.mj_step(model, data)

        viewer.sync()

print("Standing simulation closed")
