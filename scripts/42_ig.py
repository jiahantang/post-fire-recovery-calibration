import importlib, json, sys, time, datetime, hashlib
from pathlib import Path
import numpy as np, torch, yaml
from captum.attr import IntegratedGradients
from src.models.ig import prob, shuffle, reference, attention
from src.data.p3 import dataset, indices

p3 = importlib.import_module("31_train")
cfg = yaml.safe_load(Path("configs/phase4.yaml").read_text())
lab, f, seq = dataset(6)


def compute(model, x, z, b, c):
    # cuDNN eval-mode recurrent layers do not support backward.
    with torch.backends.cudnn.flags(enabled=False):
        method = IntegratedGradients(lambda u, v: prob(model, u, v))
        inputs = (x, z)
        (a, d), err = method.attribute(
            inputs,
            baselines=(b, c),
            n_steps=cfg["ig_steps"],
            internal_batch_size=len(x) * 4,
            return_convergence_delta=True,
        )
        return [v.detach().cpu().numpy() for v in (a, d, err, prob(model, x, z))]


def run(m, k):
    key = f"p4_ig_{m}_P0_{k}"
    out = Path("runs") / key
    out.mkdir(exist_ok=True)
    marker = out / "meta.json"
    if marker.exists() and json.loads(marker.read_text())["status"] == "ok":
        return
    start = time.perf_counter()
    info = dict(
        run_id=key,
        time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        git_commit=p3.rev,
        config_sha256=hashlib.sha256(
            Path("configs/phase4.yaml").read_bytes()
        ).hexdigest(),
        status="failed",
        seeds=cfg["seeds"],
    )
    try:
        path = Path(f"runs/p3_{m}_L6_P0_{k}")
        meta = json.loads((path / "meta.json").read_text())
        tr, te, *_ = indices(lab, k, "P0")
        batch = p3.Batch(m, f, seq, lab, tr, te, False)
        x, z = batch.x[len(tr) :], batch.z[len(tr) :]
        dn = f.dNBR.iloc[tr].values.astype(float)
        dn = np.where(np.isfinite(dn), dn, np.nanmedian(dn))
        b, c = [
            torch.tensor(a, device="cuda")
            for a in reference(x.cpu().numpy(), -dn.mean() / dn.std(), z.cpu().numpy())
        ]
        saved = np.load(path / "seeds.npy")
        for j, seed in enumerate(cfg["seeds"]):
            dest = out / f"{seed}.npz"
            if dest.exists():
                continue
            pred, model = p3.train(
                batch, meta["params"], seed, meta["epoch"], return_model=True
            )
            diff = np.abs(pred - saved[j])
            print(key, seed, "replay", diff.max(), diff.mean(), flush=True)
            ans = dict(
                pixel_id=lab.pixel_id.iloc[te].values.astype(str),
                max_diff=diff.max(),
                mean_diff=diff.mean(),
            )
            if m == "A2":
                ans["attention"] = attention(model, x, z)
            model.requires_grad_(False)
            for prefix in ("fit", "random"):
                if prefix == "random":
                    shuffle(model, seed + cfg["random_seed_offset"])
                for col, val in zip(
                    ["seq", "static", "err", "p"], compute(model, x, z, b, c)
                ):
                    assert np.isfinite(val).all()
                    ans[prefix + "_" + col] = val
            ans["fp32_mae"] = np.abs(ans["fit_p"] - (1 - pred[:, 11])).mean()
            np.savez(dest, **ans)
        info.update(status="ok", n_test=len(te))
    except Exception as exc:
        info["error"] = repr(exc)
        raise
    finally:
        info["seconds"] = time.perf_counter() - start
        marker.write_text(json.dumps(info))
        print(key, info["status"], flush=True)


for m in sys.argv[1:]:
    for k in range(5):
        run(m, k)
