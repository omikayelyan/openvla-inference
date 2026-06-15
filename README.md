# OpenVLA Inference on a GTX 1080 Ti

Running the OpenVLA-7B vision-language-action model on a consumer 11GB Pascal GPU
via 4-bit quantization. Feeds a camera image + plain-English instruction and returns
a 7-DoF action [dx, dy, dz, droll, dpitch, dyaw, gripper].

## Files
- `openvla_infer.py` - reusable 4-bit inference wrapper (Pascal-friendly)
- `run_libero.py` - closed-loop rollout in the LIBERO simulator
- `test_libero.py` - LIBERO environment smoke-test
- `OPENVLA_SETUP.md` - full step-by-step setup log + gotchas table

## Quick start
    conda create -n openvla python=3.10 -y
    conda activate openvla
    pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121
    python -c "from openvla_infer import OpenVLA; v=OpenVLA(); print(v.predict('scene.jpg','pick up the red object'))"

## LIBERO rollout
    MUJOCO_GL=egl python run_libero.py

Model weights (~16GB) download from Hugging Face on first run and are NOT stored here.
Key Pascal workarounds: attn_implementation="sdpa" (no flash-attn), fp16 compute.
