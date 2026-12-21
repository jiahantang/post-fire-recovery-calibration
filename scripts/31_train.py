from src.data.p3 import *
from src.models.deeprecover import DeepRecover, objective, survival
from src.models.baselines import params, fit
from src.eval.p2 import ipcw, ibs
import torch, sys, json, datetime as dt, time, optuna, subprocess, traceback
from functools import lru_cache

optuna.logging.set_verbosity(optuna.logging.WARNING)
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
rev = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
dataset = lru_cache(3)(dataset)


class Batch:
    def __init__(self, variant, f, seq, lab, tr, te, validate):
        x, z = design(f, seq, tr, te, variant)
        self.args = (
            variant,
            x.shape[2] // 2,
            z.shape[1],
            x.shape[1],
            bool(x[:, :, x.shape[2] // 2 : -3].all(2).any()),
        )
        self.n = len(tr)
        self.x, self.z, self.t, self.e = [
            torch.tensor(q, device="cuda")
            for q in [
                x,
                z,
                lab.tau.values[tr].astype(np.int64),
                lab.recovered.values[tr],
            ]
        ]
        if validate:
            w = ipcw(lab.iloc[tr], lab.tau.values[te], lab.recovered.values[te])
            self.w = [torch.tensor(v, device="cuda", dtype=torch.float32) for v in w]


def train(batch, p, seed, epochs=None, return_model=False):
    torch.manual_seed(seed)
    model = DeepRecover(*batch.args).cuda()
    count = sum(v.numel() for v in model.parameters())
    opt = torch.optim.AdamW(
        model.parameters(), lr=p["lr"], weight_decay=p["wd"], fused=True
    )
    x, z, t, e = batch.x, batch.z, batch.t, batch.e
    n = batch.n
    best = np.inf
    epoch_best = 0

    def predict():
        model.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            return torch.cat(
                [
                    survival(model(x[i : i + 1024], z[i : i + 1024])[0], model.pmf)
                    for i in range(n, len(x), 1024)
                ]
            )

    for epoch in range(1, (epochs or cfg["max_epochs"]) + 1):
        model.train()
        for ids in torch.randperm(n, device="cuda").split(cfg["batch"]):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, aux = model(x[ids], z[ids])
            loss = objective(logits, aux, t[ids], e[ids], p)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        if epochs is None:
            s = predict()
            a, b = batch.w
            v = float(
                torch.trapezoid((a * s.square() + b * (1 - s).square()).mean(0)) / 35
            )
            if not np.isfinite(v):
                raise ValueError("Non-finite validation")
            if v < best:
                best, epoch_best = v, epoch
            if epoch - epoch_best >= cfg["patience"]:
                break
    if epochs is not None:
        if return_model:
            return predict().cpu().numpy(), model
        return predict().cpu().numpy(), count
    return best, epoch_best


def task(v, L, policy, k):
    key = f"p3_{v}_L{L}_{policy}_{k}"
    path = Path("runs") / key
    path.mkdir(exist_ok=True)
    marker = path / "meta.json"
    if marker.exists() and json.loads(marker.read_text())["status"] == "ok":
        return
    now = dt.datetime.now(dt.timezone.utc)
    start = time.perf_counter()
    meta = dict(
        run_id=key,
        model=v,
        L=L,
        policy=policy,
        fold=k,
        time=now.isoformat(),
        git_commit=rev,
        config_sha256=hashlib.sha256(
            Path("configs/phase3.yaml").read_bytes()
        ).hexdigest(),
        status="failed",
    )
    try:
        lab, f, seq = dataset(L)
        tr, te, ti, vi = indices(lab, k, policy)
        old = v in ["B1", "B7"]
        if old:
            num = int(v[1])
            z = f[[f"R{L}"]] if num == 1 else f
            a, b = transform(z.iloc[ti], z.iloc[vi])
            weights = ipcw(lab.iloc[ti], lab.tau.values[vi], lab.recovered.values[vi])
        else:
            inner = Batch(v, f, seq, lab, ti, vi, True)

        def tune(trial):
            if old:
                return ibs(
                    fit(num, a, lab.iloc[ti], b, params(num, trial), 42), weights
                )
            keys = (
                ["lr", "wd"]
                + (["alpha", "sigma"] if v in ("DDH", "A8") else [])
                + (["beta"] if v == "DDH" else [])
            )
            p = {
                q: trial.suggest_float(q, *cfg[q], log=q in ["lr", "wd", "beta"])
                for q in keys
            }
            value, epoch = train(inner, p, 42)
            trial.set_user_attr("best_epoch", epoch)
            return value

        study = optuna.create_study(
            sampler=optuna.samplers.TPESampler(seed=cfg["seed"])
        )

        def progress(study, trial):
            if (trial.number + 1) % 5 == 0:
                print(
                    key,
                    trial.number + 1,
                    round(time.perf_counter() - start, 1),
                    flush=True,
                )

        study.optimize(tune, n_trials=cfg["trials"], callbacks=[progress])
        study.trials_dataframe().to_csv(path / "trials.csv", index=False)
        p = study.best_params
        epoch = study.best_trial.user_attrs.get("best_epoch", p.get("epochs"))
        fit_start = time.perf_counter()
        if old:
            a, b = transform(z.iloc[tr], z.iloc[te])
        else:
            outer = Batch(v, f, seq, lab, tr, te, False)
        seeds = cfg["seeds"] if v != "B1" else [42]
        preds = []
        for seed in seeds:
            if old:
                pred = fit(num, a, lab.iloc[tr], b, p, seed)
                count = (
                    a.shape[1]
                    if num == 1
                    else (a.shape[1] + 1) * p["width"]
                    + (p["layers"] - 1) * (p["width"] + 1) * p["width"]
                    + (p["width"] + 1) * 60
                )
            else:
                pred, count = train(outer, p, seed, epoch)
            assert (
                count < 200000
                and pred.shape == (len(te), 36)
                and np.isfinite(pred).all()
                and np.all(np.diff(pred, axis=1) < 1e-5)
            )
            preds.append(np.clip(pred, 0, 1))
        np.save(path / "seeds.npy", np.array(preds))
        df = pd.DataFrame(
            np.mean(preds, 0),
            index=lab.pixel_id.values[te],
            columns=[f"S{i}" for i in range(1, 37)],
        )
        df.index.name = "pixel_id"
        df.to_parquet(path / "oof_surv.parquet")
        meta.update(
            status="ok",
            params=p,
            epoch=epoch,
            count=count,
            seeds=seeds,
            n_train=len(tr),
            n_test=len(te),
            n_inner=len(ti),
            n_val=len(vi),
            valid_ibs=study.best_value,
            fit_seconds=time.perf_counter() - fit_start,
        )
    except Exception as exc:
        meta["error"] = repr(exc)
        raise
    finally:
        meta["seconds"] = time.perf_counter() - start
        marker.write_text(json.dumps(meta))
        print(key, meta["status"], round(meta["seconds"], 1), flush=True)


if __name__ == "__main__":
    for spec in sys.argv[1:]:
        v, l, policy, *fold = spec.split(":")
        for k in map(int, fold) if fold else range(5):
            task(v, int(l), policy, k)
