"""Single-event survival at fixed landmarks; time is measured in months."""

import torch
from torch import nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(64, 192)
        self.proj = nn.Linear(64, 64)
        self.norm1 = nn.LayerNorm(64)
        self.norm2 = nn.LayerNorm(64)
        self.ff = nn.Sequential(
            nn.Linear(64, 128), nn.GELU(), nn.Dropout(0.2), nn.Linear(128, 64)
        )
        self.drop = nn.Dropout(0.2)

    def forward(self, x, pad):
        b, t, _ = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, 4, 16).permute(2, 0, 3, 1, 4).unbind()
        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=(~pad[:, None, None, :]) if pad is not None else None,
            dropout_p=0.2 if self.training else 0.0,
        )
        x = self.norm1(x + self.drop(self.proj(y.transpose(1, 2).reshape(b, t, 64))))
        return self.norm2(x + self.drop(self.ff(x)))


def mlp(size):
    return nn.Sequential(
        nn.Linear(size, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 64), nn.ReLU()
    )


class DeepRecover(nn.Module):
    def __init__(self, variant, nvar, nstatic, length, has_padding=True):
        super().__init__()
        self.variant = variant
        self.n = nvar
        self.has_padding = has_padding
        self.pmf = variant in ["DDH", "A8"]
        inputs = 2 * nvar
        self.static = mlp(nstatic) if nstatic else None
        fused = 64 + (64 if nstatic else 0)
        if variant == "DDH":
            self.gru = nn.GRU(inputs + 1, 64, batch_first=True)
            self.attn = nn.Sequential(
                nn.Linear(64 + inputs, 64), nn.Tanh(), nn.Linear(64, 1)
            )
            self.forecast = nn.Linear(64, 8)
            fused += inputs
        elif variant == "A6":
            self.gru = nn.GRU(inputs, 64, batch_first=True)
        elif variant == "A7":
            layers = []
            for dilation in [1, 2, 4]:
                layers.extend(
                    [
                        nn.Conv1d(inputs, 64, 3, padding=dilation, dilation=dilation),
                        nn.ReLU(),
                        nn.Dropout(0.2),
                    ]
                )
                inputs = 64
            self.tcn = nn.Sequential(*layers)
        else:
            self.inp = nn.Linear(inputs, 64)
            self.cls = nn.Parameter(torch.randn(1, 1, 64) * 0.02)
            self.pos = nn.Parameter(torch.randn(1, length + 1, 64) * 0.02)
            self.time = nn.Linear(1, 64, bias=False)
            self.encoder = nn.ModuleList([Block(), Block()])
        self.head = nn.Sequential(mlp(fused), nn.Linear(64, 37 if self.pmf else 36))
        assert sum(p.numel() for p in self.parameters()) < 200000

    def forward(self, x, z):
        n = self.n
        aux = None
        if self.variant == "DDH":
            history = x[:, :-1]
            gap = (x[:, 1:, n - 1 : n] - history[:, :, n - 1 : n]) * 36
            h, _ = self.gru(torch.cat([history, gap], 2))
            last = x[:, -1]
            scores = self.attn(
                torch.cat([h, last[:, None].expand(-1, h.size(1), -1)], 2)
            )
            c = (scores.softmax(1) * h).sum(1)
            y = torch.cat([c, last], 1)
            if self.training:
                valid = 1 - x[:, 1:, n : n + 8]
                aux = (
                    (self.forecast(h).float() - x[:, 1:, :8]).square() * valid
                ).sum() / valid.sum().clamp_min(1)
        elif self.variant == "A6":
            y = self.gru(x)[0][:, -1]
        elif self.variant == "A7":
            y = self.tcn(x.transpose(1, 2)).mean(2)
        else:
            pad = (
                F.pad(x[:, :, n : n + n - 3].bool().all(2), (1, 0), value=False)
                if self.has_padding
                else None
            )
            a = self.inp(x) + self.time(x[:, :, n - 1 : n])
            h = torch.cat(
                [self.cls.to(a.dtype).expand(len(a), -1, -1), a], 1
            ) + self.pos.to(a.dtype)
            for layer in self.encoder:
                h = layer(h, pad)
            y = h[:, 0]
        if self.static is not None:
            y = torch.cat([y, self.static(z)], 1)
        return self.head(y).float(), aux


def survival(logits, pmf):
    if pmf:
        return logits.softmax(1).flip(1).cumsum(1).flip(1)[:, 1:]
    return F.logsigmoid(-logits).cumsum(1).exp()


def objective(logits, aux, t, e, params):
    # Event beyond month 36 contributes a survival term through month 36.
    e = e.bool() & (t <= 36)
    u = t.clamp(max=36)
    idx = (u - 1)[:, None]
    if logits.shape[1] == 36:
        h = F.softplus(logits).cumsum(1).gather(1, idx).flatten()
        return (h - e * logits.gather(1, idx).flatten()).mean()
    logp = logits.log_softmax(1)
    tail = logp.flip(1).logcumsumexp(1).flip(1)
    ll = logp.gather(1, idx).flatten()
    cens = tail.gather(1, u[:, None]).flatten()
    nll = -torch.where(e, ll, cens).mean()
    cum = logp.exp().cumsum(1)
    diff = cum.gather(1, idx) - cum[:, u - 1].T
    ok = e[:, None] & (t[:, None] < t[None, :])
    rank = (torch.exp(-diff / params["sigma"]) * ok).mean()
    if aux is None:
        return params["alpha"] * nll + (1 - params["alpha"]) * rank
    return nll + params["alpha"] * rank + params["beta"] * aux
