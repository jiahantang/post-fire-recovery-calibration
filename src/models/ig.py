import numpy as np
import torch
from src.models.deeprecover import survival

MONTHS = np.r_[np.arange(-36, 0), 1:7]
CHANNELS = [
    "NDVI",
    "NIRv",
    "NBR",
    "R(t)",
    "Temperature",
    "Precipitation",
    "Soil water",
    "VPD",
    "Masks",
    "Static",
]


def reference(x, zero_dnbr, z):
    """Per-pixel pre-fire calendar means after affine training normalization."""
    b = x.copy()
    pre = x[:, :36, :8].reshape(-1, 3, 12, 8)
    ok = 1 - x[:, :36, 11:19].reshape(-1, 3, 12, 8)
    count = ok.sum(1)
    avg = (pre * ok).sum(1) / np.maximum(count, 1)
    b[:, :, :8] = avg[:, MONTHS % 12]
    b[:, :, 11:19] = count[:, MONTHS % 12] == 0
    # Keep fully padded keys fixed along the integration path.
    pad = x[:, :, 11:19].all(2)
    b[pad] = x[pad]
    assert np.array_equal(b[:, :, 11:19].all(2), pad)
    static = z.copy()
    static[:, 12] = zero_dnbr
    static[:, 25] = 0
    return b, static


def prob(model, x, z):
    return 1 - survival(model(x, z)[0], model.pmf)[:, 11]


@torch.no_grad()
def shuffle(model, seed):
    rng = torch.Generator(device="cuda").manual_seed(seed)
    for p in model.parameters():
        p.copy_(
            p.flatten()[
                torch.randperm(p.numel(), generator=rng, device=p.device)
            ].reshape_as(p)
        )


@torch.no_grad()
def attention(model, x, z):
    values = []

    def hook(layer, args, qkv):
        n, t, _ = qkv.shape
        q, k, _ = qkv.view(n, t, 3, 4, 16).permute(2, 0, 3, 1, 4).unbind()
        w = q[:, :, :1] @ k.transpose(-1, -2) / 4
        pad = torch.nn.functional.pad(x[:, :, 11:19].bool().all(2), (1, 0))
        values.append(
            w.masked_fill(pad[:, None, None], -torch.inf).softmax(-1).mean(1)[:, 0, 1:]
        )

    handle = model.encoder[-1].qkv.register_forward_hook(hook)
    try:
        model(x, z)
    finally:
        handle.remove()
    return values[0].cpu().numpy()
