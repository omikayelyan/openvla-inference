import os
os.environ["MUJOCO_GL"] = "egl"
os.environ["PYOPENGL_PLATFORM"] = "egl"

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from PIL import Image

benchmark_dict = benchmark.get_benchmark_dict()
print("Available suites:", list(benchmark_dict.keys()))

task_suite = benchmark_dict["libero_spatial"]()
print("Num tasks in libero_spatial:", task_suite.n_tasks)

task = task_suite.get_task(0)
print("Task 0 instruction:", task.language)

task_bddl = os.path.join(
    get_libero_path("bddl_files"), task.problem_folder, task.bddl_file
)
env = OffScreenRenderEnv(
    bddl_file_name=task_bddl, camera_heights=256, camera_widths=256
)
env.seed(0)
env.reset()
init_states = task_suite.get_task_init_states(0)
obs = env.set_init_state(init_states[0])

img = obs["agentview_image"][::-1, ::-1]   # un-flip robosuite render
Image.fromarray(img).save("libero_frame.png")
print("Saved libero_frame.png, shape:", img.shape)
env.close()
print("LIBERO env OK.")
