"""All-record pretraining. Torch-only subset of the 9b RGB architectures.

Keep native parameter names from phase05_visual_features, phase06_bc_models,
phase07_act (no_cvae) and phase08_diffusion (rgb8). A learned offset for
each instruction is folded into the first state bias for single-task export.
"""
import torch
from torch import nn


K, T = 8, 32


class ConvBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(4, channels), nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(4, channels))

    def forward(self, x):
        return nn.functional.silu(self.layers(x))


def vision(spatial):
    layers = []
    for inc, outc in ((3, 16), (16, 32), (32, 64)):
        layers.extend([nn.Conv2d(inc, outc, 3, stride=2, padding=1, bias=False),
                       nn.GroupNorm(4, outc), nn.SiLU(), ConvBlock(outc)])
    layers.append(nn.AdaptiveAvgPool2d((3, 4)))
    if not spatial:
        layers.extend([nn.Flatten(), nn.Linear(768, 64)])
    return nn.Sequential(*layers)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.affine = nn.Linear(128, 128)
        self.conv = nn.Conv1d(64, 64, 3, padding=1)
        self.norm = nn.GroupNorm(8, 64)
        self.out = nn.Conv1d(64, 64, 3, padding=1)

    def forward(self, x, cond):
        scale, bias = self.affine(cond).unsqueeze(-1).chunk(2, dim=1)
        z = self.norm(self.conv(x)) * (1 + scale) + bias
        return x + self.out(nn.functional.silu(z))


class RealPolicy(nn.Module):
    """Instruction indices refer to meta/tasks.parquet, never episode IDs."""

    def __init__(self, kind, n_tasks):
        super().__init__()
        if kind not in ("diffusion", "act", "bc") or n_tasks < 1:
            raise ValueError((kind, n_tasks))
        self.kind = kind
        if kind == "act":
            self.state = nn.Linear(54, 64)
            self.queries = nn.Parameter(torch.randn(1, K, 64) * .02)
            self.vision = vision(spatial=True)
            self.pos = nn.Parameter(torch.randn(1, 2, 12, 64) * .02)
            args = dict(d_model=64, nhead=4, dim_feedforward=128, dropout=.1,
                        activation="gelu", batch_first=True, norm_first=True)
            self.context = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(**args), 2, norm=nn.LayerNorm(64),
                enable_nested_tensor=False)
            self.decoder = nn.TransformerDecoder(
                nn.TransformerDecoderLayer(**args), 2, norm=nn.LayerNorm(64))
            self.out = nn.Linear(64, 6)
            for p in self.parameters():
                if p.ndim == 2:
                    nn.init.xavier_uniform_(p)
        else:
            self.state = nn.Sequential(nn.Linear(54, 64), nn.SiLU())
            self.encoder = vision(spatial=False)
            if kind == "bc":
                self.head = nn.Sequential(nn.Linear(192, 128), nn.SiLU(), nn.Linear(128, 6))
            else:
                self.context = nn.Linear(192, 128)
                self.time = nn.Sequential(nn.Embedding(T + 1, 128), nn.SiLU(), nn.Linear(128, 128))
                self.input = nn.Conv1d(6, 64, 3, padding=1)
                self.blocks = nn.ModuleList([Block() for _ in range(4)])
                self.out = nn.Conv1d(64, 6, 1)
                angles = torch.arange(T + 1, dtype=torch.float64) * (torch.pi / (2 * (T + 1)))
                self.register_buffer("ab", angles.cos().square().float())
        self.task = nn.Embedding(n_tasks, 64)
        nn.init.zeros_(self.task.weight)

    def _condition(self, x, images, tasks, views):
        batch = len(x)
        if images is None:
            if views.any():
                raise ValueError("Visible camera without pixels")
            # Keep the same DDP graph on both ranks at minimal cost. All
            # visual features are masked, including learned linear biases.
            frames = x.new_zeros(1, 3, 96, 128)
        else:
            frames = images.flatten(0, 1)
        offset = self.task(tasks)
        if self.kind == "act":
            state = self.state(x) + offset
            maps = self.vision(frames).flatten(2).transpose(1, 2)
            tokens = maps.expand(2 * batch, -1, -1).reshape(batch, 2, 12, 64)
            tokens = (tokens + self.pos).flatten(1, 2)
            padding = nn.functional.pad((~views).repeat_interleave(12, dim=1), (1, 0))
            memory = self.context(torch.cat((state[:, None], tokens), dim=1),
                                  src_key_padding_mask=padding)
            decoded = self.decoder(self.queries.expand(batch, -1, -1), memory,
                                   memory_key_padding_mask=padding)
            return self.out(decoded)
        state = self.state[1](self.state[0](x) + offset)
        features = self.encoder(frames).expand(2 * batch, -1).reshape(batch, 2, 64)
        features = features.masked_fill(~views[:, :, None], 0)
        return torch.cat((state, features.flatten(1)), dim=1)

    def _noise(self, context, noisy, t):
        cond = context + self.time(t)
        z = self.input(noisy.transpose(1, 2))
        for block in self.blocks:
            z = block(z, cond)
        a = self.ab[t, None, None]
        return (1 - a).sqrt() * noisy + a.sqrt() * self.out(z).transpose(1, 2)

    def forward(self, x, images, tasks, views, y, valid, diff_mean, diff_sd):
        """Per-anchor objective. y[t,j] = (action[t+j] - q[t]) / action_sd."""
        obs = self._condition(x, images, tasks, views)
        if self.kind == "bc":
            return (self.head(obs).float() - y[:, 0]).square().mean(1)
        if self.kind == "act":
            err = (obs.float() - y).abs()
        else:
            t = torch.randint(1, T + 1, (len(x),), device=x.device)
            a = self.ab[t, None, None]
            eps = torch.randn_like(y)
            clean = ((y - diff_mean) / diff_sd).masked_fill(~valid[:, :, None], 0)
            noisy = a.sqrt() * clean + (1 - a).sqrt() * eps
            err = (self._noise(self.context(obs), noisy, t).float() - eps).square()
        return err.masked_fill(~valid[:, :, None], 0).sum((1, 2)) / (6 * valid.sum(1))

    @torch.no_grad()
    def legacy_state(self, task_id):
        """Export a two-camera state_dict for one known instruction."""
        if not 0 <= task_id < self.task.num_embeddings:
            raise ValueError(task_id)
        state = {k: v.detach().cpu().clone() for k, v in self.state_dict().items()}
        key = "state.bias" if self.kind == "act" else "state.0.bias"
        state[key] += state.pop("task.weight")[task_id]
        return state
