"""Machine-checkable scalar ledger. Row numbers count data records, excluding headers."""

from pathlib import Path
import csv, json, math

rows = []


def add(file, keys, script, units=None, intervals=None, skip=()):
    with open("reports/" + file + ".csv", encoding="utf-8-sig") as f:
        records = list(csv.DictReader(f))
    for i, rec in enumerate(records, 1):
        key = ".".join([file] + [rec[q].replace(" ", "_") for q in keys])
        for col, raw in rec.items():
            if col in skip or col in keys:
                continue
            try:
                v = float(raw)
            except ValueError:
                continue
            if not math.isfinite(v):
                continue
            metric = rec.get("metric", col)
            unit = (units or {}).get(col) or (
                "percentage points"
                if "_pp" in metric
                else "index"
                if metric in ["IBS", "ICI6", "ICI12", "ICI24", "AUC12", "C"]
                else "unitless"
            )
            lim = (intervals or {}).get(col)
            if file == "phase5_recal_summary" and col + "_low" in rec:
                lim = (col + "_low", col + "_high")
            ci = None
            if lim and all(rec[k] for k in lim):
                ci = [float(rec[k]) for k in lim]
            item = dict(
                key=key + "." + col,
                value=v,
                unit=unit,
                ci95=ci,
                source="reports/" + file + ".csv",
                row=i,
                column=col,
                script="scripts/" + script + ".py",
            )
            if ci:
                item["interval_columns"] = lim
                if file == "phase5_recal_summary":
                    item["repeat_quantiles"] = item["ci95"]
                    item["ci95"] = None
            rows.append(item)


ci = ("low", "high")
common = {
    "n": "pixels",
    "events": "fires",
    "n_train": "pixels",
    "n_test": "pixels",
    "recovered": "pixels",
    "censored": "pixels",
    "median": "months",
    "median_bias": "months",
    "N": "pixels",
    "removed_events": "fires",
    "recoveries": "pixels",
    "prob": "probability",
    "cal_fires": "fires",
    "cal_pixels": "pixels",
    "test_pixels": "pixels",
    "n_valid": "repeats",
}
add(
    "phase5_flow",
    ["region", "step"],
    "51_flow",
    dict(excluded="pixels", remaining="pixels"),
)
add("phase4_counts", ["protocol", "fold"], "47_audit", common)
for file, script in [
    ("phase4_main_fix", "44_eval"),
    ("phase4_temporal", "44_eval"),
    ("phase5_spatial", "54_spatial"),
]:
    add(
        file,
        (["protocol"] if file == "phase4_main_fix" else []) + ["model", "metric"],
        script,
        intervals={"estimate": ci, "mean": ci, "delta": ("delta_low", "delta_high")},
        skip=["low", "high", "delta_low", "delta_high"],
    )
for file, keys, script, iv in [
    (
        "phase4_au_cv",
        ["sample", "model", "aggregation"],
        "44_eval",
        {"transfer_loss": ci},
    ),
    ("phase4_au_zeroshot", ["sample", "model"], "44_eval", {}),
    (
        "phase4_au_rq3_models",
        ["region", "model", "policy"],
        "44_eval",
        {"bias12_pp": ("low_pp", "high_pp")},
    ),
    (
        "phase4_au_rq3_nonparam",
        ["region", "policy", "month"],
        "43_nonparam",
        {"delta_pp": ci},
    ),
    ("phase5_p2_censoring", ["region", "cutoff"], "53_censor", {"bias_pp": ci}),
    ("phase3_landmark", ["L", "model"], "32_eval", {}),
    ("phase4_ig_check", ["model"], "45_ig_summary", {}),
    ("phase4_ig_month", ["model", "month"], "45_ig_summary", {}),
    ("phase4_ig_channel", ["model", "channel"], "45_ig_summary", {}),
    ("phase4_attention", ["month"], "45_ig_summary", {}),
    ("phase5_params", ["model", "parameter", "fold"], "55_tables", {}),
    ("phase5_transfer_params", ["run_id"], "55_tables", {}),
]:
    add(
        file,
        keys,
        script,
        dict(
            common,
            censor_pct="percent",
            P0="probability",
            P2="probability",
            epoch="epochs",
            source_fold="fold ID",
            post_share="proportion",
            mean_abs="absolute attribution",
            random="absolute attribution",
        ),
        iv,
        ["low", "high", "low_pp", "high_pp"],
    )
add(
    "phase5_recal_summary",
    ["region", "model", "method", "pct"],
    "50_recal",
    common,
    skip=[
        q + s
        for q in [
            "beta",
            "IBS",
            "C",
            "AUC12",
            "ICI6",
            "ICI12",
            "ICI24",
            "bias12_pp",
            "cal_pixels",
        ]
        for s in ["_low", "_high"]
    ],
)
add(
    "phase4_ig_group",
    ["model", "group", "level", "month"],
    "45_ig_summary",
    {"n": "pixels", "mean_abs": "absolute attribution"},
)
add(
    "phase5_spatial_curves",
    ["model", "bin"],
    "54_spatial",
    {"n": "pixels", "pred": "probability", "observed": "probability"},
)

for op in [min, max]:
    candidates = [
        x
        for x in rows
        if x["key"].startswith("phase4_au_zeroshot.au.") and x["column"] == "bias12_pp"
    ]
    x = op(candidates, key=lambda v: v["value"])
    rows.append(
        dict(x, key="Australia.zero.bias12_pp." + op.__name__, operation=op.__name__)
    )
assert len(set(x["key"] for x in rows)) == len(rows)
Path("paper/numbers.json").write_text(
    json.dumps(rows, ensure_ascii=False, indent=1, allow_nan=False) + "\n",
    encoding="utf8",
)
print(len(rows))
