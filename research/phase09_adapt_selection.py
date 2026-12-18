"""Validation-only continuation from CPU pilot v1, before any independent rollouts.

Scale comparisons keep all layers trainable, one domain after initialization.
The development-only jaw pilot instead includes frozen and mixed candidates.
"""
WINNER = "bc"
TRANSFER = {"bc": "vision", "act": "full", "diffusion": "full"}
