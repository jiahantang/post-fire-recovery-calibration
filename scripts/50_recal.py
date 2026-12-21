from src.eval.recal import *
from src.eval.p2 import ipcw
from concurrent.futures import ProcessPoolExecutor
import json, sys

root = Path("runs/p5")


def work(arg):
    region, m = arg
    folder = root / f"{region}_{m}"
    folder.mkdir(exist_ok=True)
    sw = labels("R0")
    au = region == "R4"
    d = labels("R4") if au else sw[sw.temporal == "test"]
    train = sw if au else sw[sw.temporal == "train"]
    t, e = d.tau.values, d.recovered.values
    w = ipcw(train, t, e)
    raw = prediction(region, m, d)
    if au:
        local = prediction(region, m, d, True)
    r = risk(raw)
    rows = []
    curves = []
    fitted = []
    for pct in cfg["fractions_pct"]:
        for seed in range(cfg["repeats"]):
            ids = splits(d, seed, pct)
            cal = d.event_id.isin(ids).values
            test = ~cal
            a, h = t[test], e[test]
            weights = [v[test] for v in w]
            for method in ["zero", "offset", "cox"] + (["local"] if au else []):
                info = dict(
                    region=region,
                    model=m,
                    method=method,
                    pct=pct,
                    seed=seed,
                    cal_fires=len(ids),
                    cal_pixels=int(cal.sum()),
                    test_pixels=int(test.sum()),
                    status="ok",
                )
                if method == "zero":
                    s = raw[test]
                elif method == "local":
                    s = local[test]
                else:
                    try:
                        model = fit(t[cal], e[cal], r[cal], method == "offset")
                    except ValueError as exc:
                        (folder / f"{pct}_{seed}_{method}.npy").unlink(missing_ok=True)
                        rows.append(dict(info, status=str(exc)))
                        continue
                    info["beta"] = model[0]
                    s = predict(model, r[test])
                    assert np.isfinite(s).all() and (np.diff(s, axis=1) <= 1e-9).all()
                    np.save(folder / f"{pct}_{seed}_{method}.npy", s.astype("float32"))
                    fitted.append(
                        dict(
                            pct=pct,
                            seed=seed,
                            method=method,
                            beta=model[0],
                            center=model[1],
                            scale=model[2],
                            H=model[3].tolist(),
                        )
                    )
                rows.append(dict(info, **metrics(a, h, s, weights)))
                if au and pct == 5 and method in ("zero", "cox"):
                    for j, n, x, y in calibration(a, h, s, 12)[0]:
                        curves.append(
                            dict(
                                model=m,
                                method=method,
                                seed=seed,
                                bin=j,
                                n=n,
                                pred=x,
                                observed=y,
                            )
                        )
        print(region, m, pct, flush=True)
    (folder / "fits.json").write_text(json.dumps(fitted))
    pd.DataFrame(rows).to_csv(folder / "scores.csv", index=False)
    if curves:
        pd.DataFrame(curves).to_csv(folder / "curves.csv", index=False)


if __name__ == "__main__":
    jobs = [(z, m) for z in ["R4", "R0"] for m in cfg["models"]]
    if "--collect" not in sys.argv:
        rows = []
        for z in ["R4", "R0"]:
            d = labels(z)
            if z == "R0":
                d = d[d.temporal == "test"]
            for seed in range(cfg["repeats"]):
                for pct in cfg["fractions_pct"]:
                    rows.extend((z, pct, seed, i) for i in splits(d, seed, pct))
        pd.DataFrame(
            rows, columns=["region", "pct", "seed", "calibration_event_id"]
        ).to_csv(base / "recal_splits.csv", index=False)
        with ProcessPoolExecutor(6) as pool:
            list(pool.map(work, jobs))
    df = pd.concat([pd.read_csv(root / f"{z}_{m}/scores.csv") for z, m in jobs])
    assert (
        len(df) == 4900
        and not df.duplicated(["region", "model", "pct", "seed", "method"]).any()
    )
    df.to_csv("reports/phase5_recal.csv", index=False)
    keys = ["region", "model", "method", "pct"]
    summary = []
    for key, g in df.groupby(keys):
        row = dict(zip(keys, key))
        row["n_valid"] = int((g.status == "ok").sum())
        for q in [
            "IBS",
            "C",
            "AUC12",
            "ICI6",
            "ICI12",
            "ICI24",
            "bias12_pp",
            "cal_pixels",
            "beta",
        ]:
            for suffix, p in [("", 0.5), ("_low", 0.025), ("_high", 0.975)]:
                row[q + suffix] = g[q].quantile(p)
        summary.append(row)
    pd.DataFrame(summary).to_csv("reports/phase5_recal_summary.csv", index=False)
    pd.concat([pd.read_csv(root / f"R4_{m}/curves.csv") for m in cfg["models"]]).to_csv(
        "reports/phase5_curves.csv", index=False
    )
    print(df.status.value_counts())
