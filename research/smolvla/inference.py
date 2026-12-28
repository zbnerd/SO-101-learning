import os

os.environ["HF_HUB_OFFLINE"] = "1"

import time
import torch

from transformers import AutoTokenizer
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.utils.constants import (
    OBS_LANGUAGE_TOKENS,
    OBS_LANGUAGE_ATTENTION_MASK,
    OBS_STATE,
)

device = "cuda"

# 모델 로딩
policy = SmolVLAPolicy.from_pretrained(
    "lerobot/smolvla_base",
    local_files_only=True
).to(device).eval()

# 자연어 명령
instruction = "Pick up the red cube and place it in the box."

tokenizer = AutoTokenizer.from_pretrained(
    policy.config.vlm_model_name,
    local_files_only=True
)

tokens = tokenizer(
    instruction + "\n",
    return_tensors="pt",
    padding="max_length",
    max_length=48,
    truncation=True
)

# 테스트용 가상 관측 데이터
batch = {
    OBS_STATE: torch.zeros(1, 6, device=device),

    "observation.images.camera1":
        torch.rand(1, 3, 256, 256, device=device),

    "observation.images.camera2":
        torch.rand(1, 3, 256, 256, device=device),

    "observation.images.camera3":
        torch.rand(1, 3, 256, 256, device=device),

    OBS_LANGUAGE_TOKENS:
        tokens["input_ids"].to(device),

    OBS_LANGUAGE_ATTENTION_MASK:
        tokens["attention_mask"].bool().to(device),
}

print("=" * 60)
print("Instruction:", instruction)
print("Inference Start")

with torch.inference_mode():

    # GPU 워밍업
    policy.predict_action_chunk(batch)
    torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats()

    times = []

    # 추론 속도 10회 측정
    for i in range(10):
        start = time.perf_counter()

        actions = policy.predict_action_chunk(batch)

        torch.cuda.synchronize()

        elapsed = time.perf_counter() - start
        times.append(elapsed)

        print(f"Test {i+1}: {elapsed*1000:.2f} ms")

print("=" * 60)

avg = sum(times) / len(times)

print("Action Shape:", actions.shape)
print(f"Average Latency: {avg*1000:.2f} ms")
print(f"Chunk Inference: {1/avg:.2f} Hz")
print(f"Peak VRAM: {torch.cuda.max_memory_allocated()/1024**3:.3f} GiB")

print("Finite:", torch.isfinite(actions).all().item())

print("First 5 Actions:")
print(actions[0, :5].cpu())

print("=" * 60)
print("Inference SUCCESS")