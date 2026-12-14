"""Validate the Kaggle CUDA runtime and ACT gradients on each assigned T4."""

import json
from pathlib import Path
import sys

from smoke_policy import compact_act, runtime_versions


def run(out, seed):
    import numpy as np
    import torch
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.act.modeling_act import ACTPolicy
    from torchvision.ops import nms
    from torch.nn.functional import interpolate

    if not torch.cuda.is_available() or torch.cuda.device_count() != 2:
        raise RuntimeError("Expected two CUDA-visible Kaggle GPUs.")
    cameras = {f"observation.images.{name}": np.load(out / f"{name}-{seed}.npy", allow_pickle=False)
               for name in ("front", "wrist")}
    views = {name: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 64, 64)) for name in cameras}
    cfg = compact_act(input_features={"observation.state": PolicyFeature(type=FeatureType.STATE, shape=(6,)), **views},
                      output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(6,))})
    devices = []
    for index in range(torch.cuda.device_count()):
        device = torch.device(f"cuda:{index}")
        props = torch.cuda.get_device_properties(index)
        if "T4" not in props.name or (props.major, props.minor) != (7, 5):
            raise RuntimeError(f"Unexpected CUDA GPU: {props.name}")
        torch.cuda.reset_peak_memory_stats(device)
        model = ACTPolicy(cfg).to(device)
        # Exercise the torchvision CUDA extension along with the torch/ACT kernels.
        kept = nms(torch.tensor([[0, 0, 2, 2]], dtype=torch.float32, device=device),
                   torch.ones(1, device=device), 0.5)
        if kept.numel() != 1:
            raise RuntimeError("torchvision CUDA operation returned an unexpected result.")
        batch = {name: interpolate(torch.from_numpy(frame).to(device).permute(2, 0, 1)[None].float() / 255,
                                   size=(64, 64), mode="bilinear", align_corners=False)
                 for name, frame in cameras.items()}
        batch.update({"observation.state": torch.zeros((1, 6), device=device),
                      "action": torch.zeros((1, cfg.chunk_size, 6), device=device),
                      "action_is_pad": torch.zeros((1, cfg.chunk_size), dtype=torch.bool, device=device)})
        loss, _ = model(batch)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
        torch.cuda.synchronize(device)
        if not torch.isfinite(loss).item() or grad_norm.item() <= 0:
            raise RuntimeError("ACT did not produce a finite nonzero gradient.")
        devices.append({
            "index": index, "name": props.name, "compute_capability": [props.major, props.minor],
            "total_vram_bytes": props.total_memory, "act_loss": loss.item(), "act_gradient_norm": grad_norm.item(),
            "peak_vram_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_vram_reserved_bytes": torch.cuda.max_memory_reserved(device),
        })
        del model, batch, loss, grad_norm
    return {"act_forward_backward": "pass", "runtime": runtime_versions(), "devices": devices}


if __name__ == "__main__":
    config = json.loads(Path(sys.argv[1]).read_text())
    out = Path(sys.argv[2])
    metrics = json.loads((out / "metrics.json").read_text())
    metrics["gpu_smoke"] = run(out, config["simulation"]["seeds"][0])
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
