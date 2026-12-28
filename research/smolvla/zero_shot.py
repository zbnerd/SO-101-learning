import os
os.environ["HF_HUB_OFFLINE"] = "1"

from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor

from transformers import AutoTokenizer
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.utils.constants import (
    OBS_LANGUAGE_TOKENS,
    OBS_LANGUAGE_ATTENTION_MASK,
    OBS_STATE,
)

ROOT = Path(__file__).resolve().parents[2]
DEVICE = "cuda"
SEEDS = 10

# 사전학습 모델
policy = SmolVLAPolicy.from_pretrained(
    "lerobot/smolvla_base",
    local_files_only=True
).to(DEVICE).eval()

tokenizer = AutoTokenizer.from_pretrained(
    policy.config.vlm_model_name,
    local_files_only=True
)

# 기존 Phase 9 MuJoCo 상단 카메라 장면
path = ROOT / "figures/phase09/detections_v2.png"

sheet = Image.open(path).convert("RGB")

assert sheet.size == (1800, 675)

# 과거 bin 7100 장면의 카메라 영역
background = pil_to_tensor(
    sheet.crop((726, 53, 1074, 314))
).float() / 255.0

RED = [0.95, 0.08, 0.05]
BLUE = [0.05, 0.18, 0.95]


def make_scene(left=None, right=None):
    image = background.clone()

    for x, color in [(118, left), (230, right)]:
        if color is None:
            continue

        rgb = torch.tensor(color).view(3, 1, 1)

        image[:, 48:68, x-10:x+10] = rgb
        image[:, 65:68, x-10:x+10] = rgb * 0.65
        image[:, 48:68, x+7:x+10] = rgb * 0.8

    return image.unsqueeze(0).to(DEVICE)


scenes = {
    "A": make_scene(RED, None),
    "B": make_scene(None, RED),
    "C": make_scene(None, None),
    "D": make_scene(RED, BLUE),
    "E": make_scene(RED, BLUE),
    "F": make_scene(BLUE, RED),
    "G": make_scene(BLUE, RED),
}

instructions = {
    "red": "Pick up the red cube.\n",
    "blue": "Pick up the blue cube.\n",
}

commands = {
    "A": "red",
    "B": "red",
    "C": "red",
    "D": "red",
    "E": "blue",
    "F": "red",
    "G": "blue",
}

tokens = {
    name: tokenizer(
        text,
        return_tensors="pt",
        padding="max_length",
        max_length=48,
        truncation=True
    )
    for name, text in instructions.items()
}


@torch.inference_mode()
def predict(case, noise):
    token = tokens[commands[case]]

    batch = {
        OBS_STATE: torch.zeros(1, 6, device=DEVICE),
        "observation.images.camera1": scenes[case],
        OBS_LANGUAGE_TOKENS:
            token["input_ids"].to(DEVICE),
        OBS_LANGUAGE_ATTENTION_MASK:
            token["attention_mask"].bool().to(DEVICE),
    }

    policy.reset()

    actions = policy.predict_action_chunk(
        batch,
        noise=noise.clone()
    )

    assert actions.shape == (1, 50, 6)
    assert torch.isfinite(actions).all()

    return actions[0].float().cpu().numpy()


def rmse(a, b):
    return np.sqrt(np.mean((a - b) ** 2))


results = []
all_actions = []

print("=" * 60)
print("SmolVLA Zero-shot Experiment")
print("=" * 60)

for seed in range(SEEDS):

    generator = torch.Generator(device=DEVICE)
    generator.manual_seed(seed)

    noise = torch.randn(
        1,
        policy.config.chunk_size,
        policy.config.max_action_dim,
        generator=generator,
        device=DEVICE
    )

    actions = {
        case: predict(case, noise)
        for case in scenes
    }

    # 같은 조건을 다시 실행하는 대조군
    repeat = predict("A", noise)

    metrics = {
        "Repeat": rmse(actions["A"], repeat),

        "Position": rmse(
            actions["A"], actions["B"]
        ),

        "Removal": rmse(
            actions["A"], actions["C"]
        ),

        "Language": rmse(
            actions["D"], actions["E"]
        ),

        "LanguageSwap": rmse(
            actions["F"], actions["G"]
        ),

        "ColorSwap": rmse(
            actions["D"], actions["F"]
        ),

        "GripperLanguage": rmse(
            actions["D"][:, 5],
            actions["E"][:, 5]
        ),

        "VisualLanguageInteraction": rmse(
            actions["D"] - actions["E"],
            actions["F"] - actions["G"]
        ),
    }

    results.append(metrics)
    all_actions.append(np.stack(list(actions.values())))

    print(
        f"Seed {seed:02d} | "
        f"Position={metrics['Position']:.6f} | "
        f"Removal={metrics['Removal']:.6f} | "
        f"Language={metrics['Language']:.6f}"
    )

print("\n" + "=" * 60)
print("FINAL RESULTS")
print("=" * 60)

for key in results[0]:
    values = np.array([r[key] for r in results])

    print(
        f"{key:28s} "
        f"Mean={values.mean():.8f} "
        f"Std={values.std():.8f}"
    )

# 실험 결과 저장
out = ROOT / "results/smolvla"
out.mkdir(parents=True, exist_ok=True)

np.savez_compressed(
    out / "zero_shot_actions.npz",
    actions=np.stack(all_actions),
    cases=np.array(list(scenes)),
    seeds=np.arange(SEEDS),
)

import csv

with open(
    out / "zero_shot_metrics.csv",
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=["seed", *results[0].keys()]
    )
    writer.writeheader()

    for seed, row in enumerate(results):
        writer.writerow({"seed": seed, **row})

print("\nResults saved:", out)

print(
    "Peak VRAM:",
    round(torch.cuda.max_memory_allocated() / 1024**3, 3),
    "GiB"
)

print("Experiment Complete")