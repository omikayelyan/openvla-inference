"""Reusable OpenVLA inference wrapper (4-bit, Pascal-friendly)."""
import torch
from PIL import Image
from transformers import AutoModelForVision2Seq, AutoProcessor, BitsAndBytesConfig


class OpenVLA:
    def __init__(self, model_name="openvla/openvla-7b", unnorm_key="bridge_orig"):
        self.unnorm_key = unnorm_key
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )
        print(f"Loading processor for {model_name}...")
        self.processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
        print("Loading model in 4-bit...")
        self.model = AutoModelForVision2Seq.from_pretrained(
            model_name,
            trust_remote_code=True,
            quantization_config=bnb,
            attn_implementation="sdpa",   # Pascal: math backend
            low_cpu_mem_usage=True,
            device_map={"": 0},
        )
        print("Available unnorm_keys:", list(self.model.norm_stats.keys()))
        print("Ready.\n")

    def predict(self, image, instruction):
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")
        prompt = f"In: What action should the robot take to {instruction}?\nOut:"
        inputs = self.processor(prompt, image).to("cuda:0", dtype=torch.float16)
        return self.model.predict_action(
            **inputs, unnorm_key=self.unnorm_key, do_sample=False
        )
