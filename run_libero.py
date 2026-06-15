import os
os.environ["MUJOCO_GL"] = "egl"
os.environ["PYOPENGL_PLATFORM"] = "egl"

import numpy as np
import imageio
from PIL import Image
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from openvla_infer import OpenVLA

# --- config ---
TASK_SUITE   = "libero_spatial"
TASK_ID      = 0
CHECKPOINT   = "openvla/openvla-7b-finetuned-libero-spatial"
UNNORM_KEY   = "libero_spatial_no_noops"   # auto-corrected below if absent
NUM_WAIT     = 10     # let the scene settle after reset
MAX_STEPS    = 300
# ---------------

def normalize_gripper(a, binarize=True):   # [0,1] -> [-1,1]
    a[..., -1] = 2 * a[..., -1] - 1
    if binarize:
        a[..., -1] = np.sign(a[..., -1])
    return a

def invert_gripper(a):                      # OpenVLA close=1 -> robosuite close=-1
    a[..., -1] = -a[..., -1]
    return a

# load policy (downloads ~16GB the first time)
vla = OpenVLA(model_name=CHECKPOINT, unnorm_key=UNNORM_KEY)
keys = list(vla.model.norm_stats.keys())
if UNNORM_KEY not in keys:
    print(f"'{UNNORM_KEY}' not in checkpoint; using '{keys[0]}' instead")
    vla.unnorm_key = keys[0]

# build env
suite = benchmark.get_benchmark_dict()[TASK_SUITE]()
task = suite.get_task(TASK_ID)
instruction = task.language
print("Instruction:", instruction)
bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
env.seed(0)
env.reset()
obs = env.set_init_state(suite.get_task_init_states(TASK_ID)[0])

# settle
for _ in range(NUM_WAIT):
    obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])

# rollout
frames, success = [], False
for step in range(MAX_STEPS):
    img = obs["agentview_image"][::-1, ::-1]            # un-flip
    frames.append(img)
    action = np.asarray(vla.predict(Image.fromarray(img), instruction), dtype=np.float64)
    action = invert_gripper(normalize_gripper(action))
    obs, reward, done, info = env.step(action.tolist())
    if done:
        success = True
        print(f"SUCCESS at step {step}")
        break

if not success:
    print("Episode ended without success (try another task or more steps)")

imageio.mimsave("libero_rollout.mp4", frames, fps=20)
print(f"Saved rollout -> ~/libero_rollout.mp4 ({len(frames)} frames)")
env.close()
