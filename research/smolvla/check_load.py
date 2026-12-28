import os

# 기존 다운로드한 모델만 사용
os.environ["HF_HUB_OFFLINE"] = "1"

import time
import torch
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

device = torch.device("cuda")

print("=" * 60)
print("GPU:", torch.cuda.get_device_name(0))
print("PyTorch:", torch.__version__)
print("CUDA:", torch.version.cuda)
print("=" * 60)

# 모델 로딩
print("Loading SmolVLA...")

start = time.perf_counter()

policy = SmolVLAPolicy.from_pretrained(
    "lerobot/smolvla_base",
    local_files_only=True
)

policy = policy.to(device)
policy.eval()

torch.cuda.synchronize()

print("Loading Time:", round(time.perf_counter() - start, 2), "sec")

# 파라미터 확인
total_params = sum(p.numel() for p in policy.parameters())
trainable_params = sum(
    p.numel() for p in policy.parameters() if p.requires_grad
)

print("=" * 60)
print(f"Total Parameters: {total_params:,}")
print(f"Trainable Parameters: {trainable_params:,}")
print(f"Frozen Parameters: {total_params - trainable_params:,}")
print(f"Trainable Ratio: {trainable_params / total_params * 100:.2f}%")

# GPU 메모리 확인
print("=" * 60)
print("Device:", next(policy.parameters()).device)
print(f"VRAM Allocated: {torch.cuda.memory_allocated() / 1024**3:.3f} GB")
print(f"VRAM Reserved: {torch.cuda.memory_reserved() / 1024**3:.3f} GB")
print(f"Peak VRAM: {torch.cuda.max_memory_allocated() / 1024**3:.3f} GB")

# 모델 설정 확인
print("=" * 60)
print("Input Features:", policy.config.input_features)
print("Output Features:", policy.config.output_features)
print("Chunk Size:", policy.config.chunk_size)
print("Action Steps:", policy.config.n_action_steps)

print("=" * 60)
print("SmolVLA Loading SUCCESS")