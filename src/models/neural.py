import numpy as np, torch
from torch import nn
from pycox.models import CoxPH, DeepHitSingle, LogisticHazard


def breslow(logh, time, event):
    # Monthly ties share the full risk set at each event time.
    y = logh.flatten()
    total = torch.zeros(61, device=y.device).scatter_add(
        0, time, torch.exp(y - y.max())
    )
    risk = total.flip(0).cumsum(0).flip(0)
    return (
        (torch.log(risk[time].clamp_min(1e-32)) + y.max() - y) * event
    ).sum() / event.sum()


def neural(k, a, t, e, b, p, seed, horizon=60):
    if horizon == 36:
        e = e & (t <= horizon)
        t = np.minimum(t, horizon)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    modules = []
    n = a.shape[1]
    for _ in range(p["layers"]):
        modules.extend([nn.Linear(n, p["width"]), nn.ReLU(), nn.Dropout(p["drop"])])
        n = p["width"]
    net = nn.Sequential(*modules, nn.Linear(n, 1 if k == 5 else horizon)).to(device)
    if k == 5:
        model = CoxPH(net, device=device, loss=breslow)
    elif k == 6:
        model = DeepHitSingle(net, device=device, alpha=p["alpha"], sigma=p["sigma"])
    else:
        model = LogisticHazard(net, device=device)
    opt = torch.optim.Adam(net.parameters(), lr=p["lr"], weight_decay=p["wd"])
    x, d, v, z = [
        torch.as_tensor(np.ascontiguousarray(q), device=device, dtype=typ)
        for q, typ in [
            (a, torch.float32),
            (t, torch.long),
            (e, torch.float32),
            (b, torch.float32),
        ]
    ]
    net.train()
    for epoch in range(p["epochs"]):
        for j in torch.randperm(len(x), device=device).split(len(x) if k == 5 else 512):
            opt.zero_grad(set_to_none=True)
            phi = net(x[j])
            u, h = d[j], v[j]
            if k == 5:
                loss = model.loss(phi, u, h)
            elif k == 7:
                loss = model.loss(phi, u - 1, h)
            else:
                rank = h[:, None].bool() & (
                    (u[:, None] < u[None, :])
                    | ((u[:, None] == u[None, :]) & (~h[None, :].bool()))
                )
                loss = model.loss(phi, u - 1, h, rank.float())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
    net.eval()
    with torch.no_grad():
        if k == 5:
            train = net(x).flatten().cpu().numpy().astype(float)
            test = net(z).flatten().cpu().numpy().astype(float)
            risks = np.bincount(t, weights=np.exp(train), minlength=61)[::-1].cumsum()[
                ::-1
            ]
            dh = np.bincount(t, weights=e, minlength=61)[1:37] / np.maximum(
                risks[1:37], 1e-100
            )
            return np.exp(-np.outer(np.exp(test), dh.cumsum()))
        return model.predict_surv(z, numpy=True)[:, :36]
