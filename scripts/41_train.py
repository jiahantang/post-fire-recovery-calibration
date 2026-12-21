import time, sys, json, datetime, subprocess, hashlib, importlib, optuna, torch
from functools import lru_cache
from pathlib import Path
import numpy as np, pandas as pd, yaml
from src.data.p3 import base, dataset, indices, transform
from src.models.baselines import params
from src.models.p4 import boost
from src.eval.p2 import ibs, ipcw
from filelock import FileLock

p3 = importlib.import_module("31_train")
cfg = yaml.safe_load(Path("configs/phase4.yaml").read_text())
p3.cfg = cfg
r = Path("runs")


@lru_cache(None)
def data(area):
    if area == "sw":
        return dataset(6)
    if area == "au":
        d = pd.read_parquet(base / "selection_R4.parquet")
        f = pd.read_parquet(base / "features_R4.parquet").set_index("pixel_id")
        assert np.array_equal(f.index, d.pixel_id)
        return d, f, np.load(base / "seq_R4_cap.npy")
    d, f, x = data("sw")
    b, g, y = data("au")
    assert list(f) == list(g)
    return (
        pd.concat([d, b], ignore_index=True),
        pd.concat([f, g]),
        np.concatenate([x, y]),
    )


def parts(mode, k, policy):
    d, f, x = data(
        "au" if mode in ("au", "weather") else "both" if mode == "zero" else "sw"
    )
    if mode == "zero":
        n = len(data("sw")[0])
        return d, f, x, np.arange(n), np.arange(n, len(d)), None, None
    if mode == "time":
        tr = d.temporal == "train"
        assert np.array_equal(tr, d.t0 // 100 <= 2015)
        d = d.assign(fold=(~tr).astype(int))
        assert not set(d.pixel_id[tr]) & set(d.pixel_id[~tr])
        k = 1
    if mode == "weather":
        use = ~d.missing.values
        d, f, x = d.loc[use].reset_index(drop=True), f.loc[use], x[use]
    return d, f, x, *indices(d, k, policy)


def source(m):
    # Use the actual inner optimum closest to the five-fold median ranks.
    rows = []
    for j in range(5):
        key = (
            f"p4_fix_{m}_P0_{j}"
            if m in ["B6", "B7"]
            else f"p2_B4_P0_{j}"
            if m == "B4"
            else f"p3_{m}_L6_P0_{j}"
        )
        h = json.loads((r / key / "meta.json").read_text())
        rows.append(
            dict(h["params"], epochs=h.get("epoch") or h["params"].get("epochs", 0))
        )
    rank = pd.DataFrame(rows).rank()
    i = int((rank - 3).abs().sum(axis=1).idxmin())
    p = rows[i]
    epoch = p["epochs"]
    if m not in ["B6", "B7"]:
        p.pop("epochs")
    return p, epoch, i


def task(mode, m, policy, k):
    assert m in cfg["panel"]
    key = f"p4_{mode}_{m}_{policy}_{k}"
    path = r / key
    path.mkdir(exist_ok=True)
    marker = path / "meta.json"
    if marker.exists() and json.loads(marker.read_text())["status"] == "ok":
        return
    start = time.perf_counter()
    meta = dict(
        run_id=key,
        time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        git_commit=p3.rev,
        config_sha256=hashlib.sha256(
            Path("configs/phase4.yaml").read_bytes()
        ).hexdigest(),
        status="failed",
    )
    try:
        d, f, x, tr, te, ti, vi = parts(mode, k, policy)
        old = m.startswith("B")
        if old:
            from src.models.neural import neural

            num = int(m[1])
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = True
        else:
            torch.backends.cuda.matmul.allow_tf32 = True

        def prepare(a, b, inner):
            if old:
                u, v = transform(f.iloc[a], f.iloc[b])
                y = d.iloc[a]
                if num == 4:
                    return lambda p, seed: boost(u, y, v, p, seed)
                return lambda p, seed: neural(
                    num, u, y.tau.values, y.recovered.values, v, p, seed, horizon=36
                )
            return p3.Batch(m, f, x, d, a, b, inner)

        if mode == "weather":
            full = json.loads((r / f"p4_au_{m}_P0_{k}/meta.json").read_text())
            assert full["status"] == "ok"
            p, epoch = full["params"], full["epoch"]
            meta["source_fold"] = k
        elif mode == "zero":
            p, epoch, i = source(m)
            meta["source_fold"] = i
        else:
            val = prepare(ti, vi, True)
            w = ipcw(d.iloc[ti], d.tau.values[vi], d.recovered.values[vi])

            def objective(t):
                if old:
                    return ibs(val(params(num, t), 42), w)
                keys = (
                    ["lr", "wd"]
                    + (["alpha", "sigma"] if m in ("DDH", "A8") else [])
                    + (["beta"] if m == "DDH" else [])
                )
                h = {
                    q: t.suggest_float(q, *cfg[q], log=q in ["lr", "wd", "beta"])
                    for q in keys
                }
                v, ep = p3.train(val, h, 42)
                t.set_user_attr("best_epoch", ep)
                return v

            study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=42))

            def progress(s, t):
                if (t.number + 1) % 5 == 0:
                    print(
                        key,
                        t.number + 1,
                        round(time.perf_counter() - start, 1),
                        flush=True,
                    )
                    s.trials_dataframe().to_csv(path / "trials.csv", index=False)

            study.optimize(objective, n_trials=30, callbacks=[progress])
            p = study.best_params
            epoch = study.best_trial.user_attrs.get("best_epoch", p.get("epochs"))
            meta.update(valid_ibs=study.best_value, n_inner=len(ti), n_val=len(vi))
            del val
        final = prepare(tr, te, False)
        seeds = cfg["seeds"] if mode == "zero" or m != "B4" else [42]
        preds = []
        for seed in seeds:
            a = final(p, seed) if old else p3.train(final, p, seed, epoch)[0]
            assert (
                a.shape == (len(te), 36)
                and np.isfinite(a).all()
                and (np.diff(a, axis=1) <= 1e-5).all()
            )
            preds.append(np.clip(a, 0, 1))
        np.save(path / "seeds.npy", np.asarray(preds))
        df = pd.DataFrame(
            np.mean(preds, 0),
            index=d.pixel_id.iloc[te],
            columns=[f"S{i}" for i in range(1, 37)],
        )
        df.to_parquet(path / "oof_surv.parquet")
        meta.update(
            params=p,
            epoch=epoch,
            seeds=seeds,
            n_train=len(tr),
            n_test=len(te),
            status="ok",
        )
    except Exception as e:
        meta["error"] = repr(e)
        raise
    finally:
        meta["seconds"] = time.perf_counter() - start
        marker.write_text(json.dumps(meta))
        print(key, meta["status"], round(meta["seconds"], 1), flush=True)


if __name__ == "__main__":
    for a in sys.argv[1:]:
        mode, m, pol, *fold = a.split(":")
        for k in (
            map(int, fold) if fold else range(1 if mode in ["zero", "time"] else 5)
        ):
            with FileLock(f".local/p4_{mode}_{m}_{pol}_{k}.lock"):
                task(mode, m, pol, k)
