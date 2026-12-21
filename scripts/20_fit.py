import json, time, sys, hashlib, subprocess, datetime as dt, traceback
import numpy as np, pandas as pd, optuna
from sklearn.model_selection import GroupShuffleSplit
from src.data.p2 import base, cfg, Path
from src.models.baselines import fit, params, transform
from src.eval.p2 import ibs, ipcw

optuna.logging.set_verbosity(optuna.logging.WARNING)
folds = pd.read_csv(base / "folds_R0.csv")
lab = pd.read_parquet(base / "selection_R0.parquet")
x = pd.read_parquet(base / "features_R0_L6_theta0.90.parquet").set_index("pixel_id")
assert np.array_equal(lab.pixel_id, x.index) and lab.pixel_id.equals(folds.pixel_id)
rev = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def output(key, pred):
    folder = Path("runs") / key
    folder.mkdir(exist_ok=True)
    a = pd.concat(pred).sort_index()
    assert a.index.is_unique and a.notna().all().all()
    a.index = lab.pixel_id.values[a.index]
    a.index.name = "pixel_id"
    a.columns = [f"S{i}" for i in range(1, 37)]
    a.to_parquet(folder / "oof_surv.parquet")


def task(k, policy, split):
    key = f"p2_B{k}_{policy}_{split}"
    folder = Path("runs") / key
    folder.mkdir(exist_ok=True)
    marker = folder / "meta.json"
    if marker.exists() and json.loads(marker.read_text())["status"] == "ok":
        return
    now = dt.datetime.now(dt.timezone.utc)
    meta = dict(
        run_id=key,
        time=now.isoformat(),
        git_commit=rev,
        config_sha256=hashlib.sha256(
            Path("configs/phase2.yaml").read_bytes()
        ).hexdigest(),
        seed=cfg["seed"],
        data_version="R0-confirmation-6592b9d",
        status="failed",
    )
    start = time.perf_counter()
    try:
        train = (
            (folds.temporal == "train")
            if split == "time"
            else (folds.fold != int(split))
        )
        test = np.flatnonzero(~train)
        if policy == "P1":
            train = train & ~lab.reburn
        if policy == "P2":
            train = train & lab.recovered
        tr = np.flatnonzero(train)
        inner = GroupShuffleSplit(
            1, test_size=cfg["validation"], random_state=cfg["seed"]
        )
        ti, vi = next(inner.split(tr, groups=folds.component.values[tr]))
        ti, vi = tr[ti], tr[vi]
        assert not set(folds.event_id.iloc[ti]) & set(folds.event_id.iloc[vi])
        z = x[["R6"]] if k == 1 else x
        a, b = transform(z.iloc[ti], z.iloc[vi])
        valid = lab.iloc[vi]
        w = ipcw(lab.iloc[ti], valid.tau.values, valid.recovered.values)

        def objective(trial):
            s = fit(k, a, lab.iloc[ti], b, params(k, trial), cfg["seed"])
            return ibs(s, w)

        p = {}
        if k:
            study = optuna.create_study(
                sampler=optuna.samplers.TPESampler(seed=cfg["seed"])
            )
            study.optimize(objective, n_trials=cfg["trials"])
            study.trials_dataframe().to_csv(folder / "trials.csv", index=False)
            assert (
                len(study.get_trials(states=[optuna.trial.TrialState.COMPLETE]))
                == cfg["trials"]
            )
            p = study.best_params
            meta["valid_ibs"] = study.best_value
        a, b = transform(z.iloc[tr], z.iloc[test])
        secs = time.perf_counter()
        seeds = cfg["seeds"] if k >= 5 else [cfg["seed"]]
        allpred = []
        for seed in seeds:
            pred = fit(k, a, lab.iloc[tr], b, p, seed)
            assert (
                pred.shape == (len(test), 36)
                and np.isfinite(pred).all()
                and np.all(np.diff(pred, axis=1) <= 1e-5)
            )
            frame = pd.DataFrame(np.clip(pred, 0, 1), index=test)
            if k >= 5:
                output(key + f"_seed{seed}", [frame])
            allpred.append(frame.values)
        output(key, [pd.DataFrame(np.mean(allpred, axis=0), index=test)])
        meta.update(
            status="ok",
            seeds=seeds,
            params=p,
            n_train=len(tr),
            n_test=len(test),
            n_inner=len(ti),
            n_valid=len(vi),
            fit_seconds=time.perf_counter() - secs,
        )
    except Exception as exc:
        meta["error"] = repr(exc)
        raise
    finally:
        meta["seconds"] = time.perf_counter() - start
        marker.write_text(json.dumps(meta))
        print(key, meta["status"], round(meta["seconds"], 2), flush=True)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        k, policy, split = arg.split(":")
        try:
            from filelock import FileLock

            with FileLock(f".local/p2_B{k}_{policy}_{split}.lock"):
                task(int(k), policy, split)
        except Exception:
            traceback.print_exc()
