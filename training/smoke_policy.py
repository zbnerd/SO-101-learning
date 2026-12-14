"""Shared compact ACT configuration for infrastructure smoke runs."""

import importlib.metadata


def compact_act(**features):
    from lerobot.policies.act.configuration_act import ACTConfig

    return ACTConfig(device="cuda", push_to_hub=False, pretrained_backbone_weights=None,
                     dim_model=128, n_heads=4, dim_feedforward=512, n_encoder_layers=1,
                     n_decoder_layers=1, n_vae_encoder_layers=1, latent_dim=16,
                     chunk_size=4, n_action_steps=4, **features)


def runtime_versions():
    import torch
    import torchvision

    return {
        "torch": str(torch.__version__), "torchvision": torchvision.__version__,
        "cuda": torch.version.cuda,
        **{name: importlib.metadata.version(name) for name in ("lerobot", "numpy", "av", "accelerate")},
    }
