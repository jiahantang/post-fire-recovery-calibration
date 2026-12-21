import csv, json, hashlib
from pathlib import Path
import numpy as np, pandas as pd, pytest
from src.eval.recal import fit, predict, risk, cfg, base, labels, splits
from scipy.special import expit


def test_ledger_every_scalar():
    entries = json.loads(Path("paper/numbers.json").read_text(encoding="utf8"))
    assert len(entries) > 1000 and len({a["key"] for a in entries}) == len(entries)
    sources = {}
    for x in entries:
        path = x["source"]
        if path not in sources:
            with open(path, encoding="utf-8-sig") as f:
                sources[path] = list(csv.DictReader(f))
        row = sources[path][x["row"] - 1]
        assert x["value"] == float(row[x["column"]]), x["key"]
        assert Path(x["script"]).is_file() and x["unit"]
        if x.get("interval_columns"):
            ends = [float(row[j]) for j in x["interval_columns"]]
            assert ends == (x["ci95"] or x["repeat_quantiles"]) and ends[0] <= ends[1]
        if "operation" in x:
            vals = [float(v[x["column"]]) for v in sources[path] if v["sample"] == "au"]
            assert x["value"] == {"min": min, "max": max}[x["operation"]](vals)


def test_repeats_and_percentiles():
    d = pd.read_csv("reports/phase5_recal.csv")
    idx = ["region", "model", "method", "pct"]
    assert len(d) == 4900 and not d.duplicated(idx + ["seed"]).any()
    v = pd.read_csv("reports/phase5_recal_summary.csv").set_index(idx).sort_index()
    assert (d.groupby(idx).size() == 20).all()
    assert (d.groupby(idx).IBS.count() == v.n_valid).all()
    for q in [
        "IBS",
        "C",
        "ICI6",
        "ICI12",
        "ICI24",
        "bias12_pp",
        "AUC12",
        "cal_pixels",
        "beta",
    ]:
        for p, s in [(0.025, "_low"), (0.5, ""), (0.975, "_high")]:
            np.testing.assert_allclose(
                d.groupby(idx)[q].quantile(p), v[q + s], atol=1e-10, equal_nan=True
            )


def test_breslow():
    x = np.log(np.array([1.0, 2.0, 3.0, 4.0]))
    t = np.array([1, 1, 2, 4])
    e = np.array([1, 1, 1, 0], bool)
    s = predict(fit(t, e, x, True), x)
    np.testing.assert_allclose(
        s[0, :3], np.exp(-np.array([0.2, 0.2 + 1 / 7, 0.2 + 1 / 7]))
    )
    assert (np.diff(s, axis=1) <= 0).all()
    with pytest.raises(ValueError):
        fit(np.arange(1, 5), e, -x)
    # Two subjects with a single earlier event have no finite slope.
    with pytest.raises(ValueError):
        fit(np.array([1, 2]), np.array([True, True]), np.array([0.01, 0.02]))
    from sksurv.linear_model import CoxPHSurvivalAnalysis
    from sksurv.util import Surv

    x = x[[2, 1, 3, 0]]
    a = fit(t, e, x)
    m = CoxPHSurvivalAnalysis(ties="breslow", tol=1e-12).fit(
        x[:, None], Surv.from_arrays(e, t)
    )
    np.testing.assert_allclose(a[0], m.coef_[0], atol=1e-6)
    np.testing.assert_allclose(
        predict(a, x)[:, [0, 1, 3]],
        m.predict_survival_function(x[:, None], return_array=True),
        atol=1e-6,
    )


def test_paper_files():
    from PIL import Image

    for tag in [*range(1, 9), "_p2_censoring", *[f"S{i}" for i in range(1, 6)]]:
        p = Path("figures/paper") / f"fig{tag}"
        with Image.open(p.with_suffix(".png")) as image:
            assert min(image.info["dpi"]) > 299
        pdf = p.with_suffix(".pdf").read_bytes()
        assert (
            pdf.startswith(b"%PDF")
            and b"Arial" in pdf
            and b"/Subtype /Image" not in pdf
        )
    for tag in [*range(1, 6), "S1", "S2", "S3"]:
        p = Path("tables/paper") / f"table{tag}"
        assert len(pd.read_csv(p.with_suffix(".csv"))) > 0
        assert p.with_suffix(".md").exists()
        assert "toprule" in p.with_suffix(".tex").read_text(encoding="utf8")


def test_release():
    folder = Path("data/release")
    if not (folder / "folds_R4.csv").exists():
        pytest.skip("large files in offline bundle")
    for line in (folder / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        with (folder / name).open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == digest
    df = pd.read_csv(folder / "recal_splits.csv")
    for z in ["R0", "R4"]:
        d = pd.read_parquet(folder / f"selection_{z}.parquet")
        if z == "R0":
            d = d[pd.read_csv(folder / "folds_R0.csv").temporal == "test"]
        for (pct, seed), a in df[df.region == z].groupby(["pct", "seed"]):
            ids = splits(d, seed, pct)
            np.testing.assert_array_equal(ids, a.calibration_event_id)
            keep = d.event_id.isin(ids)
            assert not set(d.event_id[keep]) & set(d.event_id[~keep])
