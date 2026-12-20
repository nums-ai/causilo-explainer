"""Cross-request comparisons using only complete, verified ledgers."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .extract import recover
from .replay import replay, training_replay
from .report import interval, report

KEY = ["dataset", "shift", "seed"]


def read(root, name):
    ledger = Path(__file__).with_name("receipts.tsv")
    request = {t: r for t, _, r in (row.split() for row in ledger.read_text().splitlines())}[name]
    dest = root / f"{name}-{request}"
    return pd.read_json(recover(dest / "output"), lines=True, precise_float=True)


def compare_numeric(data, methods, candidates):
    data = data.dropna(subset=["method"]).copy()
    if data.duplicated(KEY + ["method"]).any():
        raise ValueError("Duplicate numeric records")
    for k in ("table", "mask"):
        if data[k].isna().any() or data.groupby(KEY)[k].nunique().max() > 1:
            raise ValueError("Mismatched " + k)
    if "scorable" in data:
        data = data[~data.scorable.eq(False)]
    p = data.pivot(index=KEY, columns="method", values="nrmse").reindex(columns=methods + candidates)
    coverage = p.count().to_dict()
    p = p.dropna()
    result = dict(coverage=coverage, paired=len(p), expected=462)
    if p.empty:
        return result
    means = p.groupby(level="dataset").mean().mean()
    fixed = means[methods].idxmin()
    dataset_means = p.groupby(level="dataset").mean()
    draws = np.random.default_rng(42).integers(len(dataset_means), size=(10000, len(dataset_means)))

    def ratio_ci(candidate):
        sample = dataset_means[[candidate, fixed]].to_numpy()[draws].mean(axis=1)
        if np.any(sample[:, 1] <= 0):
            return None
        return np.quantile(sample[:, 0] / sample[:, 1] - 1, [0.025, 0.975]).tolist()

    result.update(
        fixed=fixed,
        means=means.to_dict(),
        candidates={
            c: dict(
                relative_gap=means[c] / means[fixed] - 1,
                relative_ci95=ratio_ci(c),
                dataset_wins=int((dataset_means[c] < dataset_means[fixed]).sum()),
                wins=int((p[c] < p[fixed]).sum()),
                paired_delta=interval(p[c] - p[fixed]),
            )
            for c in candidates
        },
    )
    return result


def numeric(root):
    original = read(root, "numeric")
    failed = original[original.method == "tabimpute"]
    if len(failed) != 462 or not failed.error.str.contains("No module named 'tabpfn'", na=False).all():
        raise ValueError("Unexpected recovery scope")
    replacement = read(root, "tabimpute")
    matched = failed.merge(replacement, on=KEY + ["mask", "table", "method"], validate="one_to_one")
    if len(matched) != len(replacement) or len(matched) != 462:
        raise ValueError("Incomplete or mismatched recovery")
    extra = ["mice", "tabsil", "missforest"]
    pilot = read(root, "missbench")
    baseline = pilot[pilot.method.isin(extra)]
    budget = read(root, "budget")
    median = pd.read_json(root / "local/full/scores.jsonl", lines=True, precise_float=True)
    median = median[~median["shift"].str.startswith("openml")]
    full = pd.concat(
        [
            original[original.method != "tabimpute"],
            replacement,
            baseline,
            read(root, "remaining"),
            budget,
            median,
        ],
        ignore_index=True,
    )
    result = compare_numeric(
        full,
        ["chained_cached", "matrixformer_plus", "tabimpute", "median", *extra],
        ["batch1", "batch8", "budget"],
    )
    result["original_failure_count"] = len(failed)
    warm = read(root, "warm")
    timed = warm[warm.method == "chained_cached"].merge(
        budget, on=KEY + ["table", "mask", "device"], validate="one_to_one"
    )
    if len(timed) == 32:

        def pooled(col):
            values = np.array(timed[col].tolist(), float)
            if values.shape != (32, 20) or not np.isfinite(values).all() or values.min() <= 0:
                raise ValueError("Incomplete timing")
            return float(np.quantile(values, 0.95))

        result["warm_ratio_separate_jobs"] = pooled("warm_seconds_y") / pooled("warm_seconds_x")
    return result


def strict_replay(choices, extension):
    # Reuse the fit once per observed train hash, independent of the query.
    fixed = extension[extension.method.isin(["native", "median", "indicator", "pr12"])]
    ancillary = extension[extension.method.isin(["multiple", "augmented"])]
    return training_replay(choices, fixed, ancillary)


def downstream(root, corrected=False):
    scores = training_replay(read(root, "oof"), read(root, "rq2"), read(root, "supplement"))
    fixed = scores[scores.method != "policy"].dropna(axis=1, how="all")
    parts = [scores]
    for name, label in [("batch", "batch_raw"), ("thin", "batch_thin")]:
        joined = replay(read(root, name), fixed)
        parts.append(joined[joined.method == "policy"].assign(method=label))
    timed = read(root, "gate")
    parts.append(timed[timed.method == "gate"])
    parts.append(read(root, "specialist"))
    if corrected:
        extension = read(root, "expand_pilot_retry")
        extension = strict_replay(read(root, "oof"), extension)
        keys = extension[KEY].drop_duplicates()
        if len(keys) != 84:
            raise ValueError("Incomplete extension")
        original = pd.concat(parts, ignore_index=True)
        marked = original.merge(keys, how="left", on=KEY, indicator=True, validate="many_to_one")
        kept = marked[marked["_merge"] == "left_only"].drop(columns="_merge")
        adaptive = read(root, "hybrid")
        parts = [kept, extension, adaptive[adaptive.method == "adaptive"]]
        if corrected == "complete":
            choices = read(root, "additional")
            base = extension[extension.method != "policy"].dropna(axis=1, how="all")
            for label in ("batch_raw", "batch_thin"):
                subset = choices[choices.method == label].drop(columns="method")
                joined = replay(subset, base)
                parts.append(joined[joined.method == "policy"].assign(method=label))
    path = root / ("corrected-pilot.jsonl" if corrected else "paired-pilot.jsonl")
    pd.concat(parts, ignore_index=True).to_json(path, orient="records", lines=True, double_precision=15)
    return report(path, "corrected" if corrected else "rq2")


def repair_primary(original, replacement):
    # The routing rule stays fixed. Reproduce native with explicit class
    # alignment and verify the 40 invalid predictions before replacement.
    affected = original.dataset.astype(str).isin(
        ["1049", "1050", "1067", "1068"]
    ) & original.method.isin(["adaptive", "specialist", "native"])
    key = KEY + ["mask", "split", "method", "device"]
    pairs = original[affected].merge(replacement, on=key, validate="one_to_one")
    if len(pairs) != 60 or len(replacement) != 60 or affected.sum() != 60:
        raise ValueError("Boolean correction scope")
    controls = pairs.method == "native"
    if controls.sum() != 20 or not np.allclose(
        pairs.loc[controls, "loss_x"], pairs.loc[controls, "loss_y"], atol=1e-6, rtol=1e-5
    ):
        raise ValueError("Native loss changed")
    if not np.allclose(pairs.loc[~controls, "loss_x"], np.log(2)) or not np.isfinite(pairs.loss_y).all():
        raise ValueError("Unexpected invalid predictions")
    return pd.concat([original[~affected], replacement], ignore_index=True)


def replacement(root):
    changes = read(root, "replace")
    controls = read(root, "capacity")
    keys = KEY + ["mask", "split", "device"]
    comparisons = controls.pivot(index=keys, columns="method", values="loss").reset_index()
    frame = changes.merge(comparisons, on=keys, validate="one_to_one")
    if len(frame) != 200 or not frame.selected.isin(["replace", "reuse"]).all():
        raise ValueError("Incomplete replacement control")
    frame = frame[frame["shift"] != "original-original"].set_index(KEY)
    result = {"computed": int((frame.selected == "replace").sum())}
    for method in ["light", "half", "replace"]:
        values = frame.hybrid4.copy()
        m = frame.selected == "replace"
        values.loc[m] = frame.loc[m, "variants"].map(lambda v: v[method]["loss"])
        ratio = values / frame.native4
        result[method] = dict(
            gain=interval(1 - ratio),
            harm_over_1pct=int((ratio > 1.01).sum()),
            delta_vs_hybrid=interval(1 - values / frame.hybrid4),
            wins=int((ratio.groupby(level="dataset").mean() < 1).sum()),
        )
    return result


def repair_empty(original, replacement):
    failed = original[original.error.notna()]
    if (
        original.device.nunique() != 1
        or not replacement.device.isin(original.device.dropna().unique()).all()
    ):
        raise ValueError("Recovery device mismatch")
    failed = failed.assign(device=failed.device.fillna(original.device.dropna().iloc[0]))
    key = KEY + ["method", "mask", "split", "device"]
    match = failed[key].merge(replacement, on=key, validate="one_to_one")
    if (
        len(match) != 40
        or len(failed) != 40
        or len(replacement) != 40
        or not match.dataset.astype(str).eq("38").all()
        or not match.dropped.eq(1).all()
        or not np.isfinite(match.loss).all()
    ):
        raise ValueError("Unexpected empty-column recovery scope")
    return pd.concat([original[original.error.isna()], replacement], ignore_index=True)


def affine(root):
    key = KEY + ["mask", "split", "device"]
    scores = read(root, "affine")
    matched = read(root, "capacity").pivot(index=key, columns="method", values="loss").reset_index()
    primary = read(root, "hybrid")
    native = primary[primary.method == "native"][key + ["loss"]].rename(columns={"loss": "native"})
    data = scores.merge(matched, on=key, validate="one_to_one").merge(
        native, on=key, validate="one_to_one"
    )
    if len(data) != 200 or data.reused.isna().any():
        raise ValueError("Incomplete affine panel")
    data = data[data["shift"] != "original-original"].set_index(KEY)
    loss = data.loss.where(~data.reused, data.hybrid4)
    if not np.isfinite(loss).all():
        raise ValueError("Missing predictions")
    return {
        m: dict(
            computed=int((~data.reused).sum()),
            gain=interval(1 - loss / data[m]),
            harm_over_1pct=int((loss / data[m] > 1.01).sum()),
        )
        for m in ("native", "native4", "hybrid4")
    }


def latency_interval(frame):
    values = frame.pivot(index=KEY, columns="method", values="warm_seconds")
    if len(values) != 462 or values.isna().any().any():
        raise ValueError("Incomplete timing panel")
    arrays = [np.stack(values[m]).reshape(42, 11, 20) for m in ("budget", "chained_cached")]
    if not (values.groupby(level="dataset").size() == 11).all():
        raise ValueError("Unbalanced panel")
    rng = np.random.default_rng(42)
    ratios = []
    for _ in range(100):
        ids = rng.integers(42, size=(100, 42))
        candidate, base = [np.quantile(a[ids].reshape(100, -1), 0.95, axis=1) for a in arrays]
        ratios.extend(1 - candidate / base)
    return np.quantile(ratios, [0.025, 0.975]).tolist()


def wide_part(frame, flag):
    part = frame[frame[flag].eq(True)].copy()
    if flag == "recon":
        pairs = part["shift"].str.split("-")
        if not pairs.map(lambda pair: len(pair) == 2 and pair[0] == pair[1]).all():
            raise ValueError("Non-matching reconstruction masks")
        part["shift"] = pairs.str[0]
    return part


def combined_downstream(root):
    downstream(root, "complete")
    pilot = pd.read_json(root / "corrected-pilot.jsonl", lines=True, precise_float=True)
    regular = strict_replay(read(root, "strict"), read(root, "expand_regular_retry"))
    general = read(root, "generalize")
    general = general[(general.method == "adaptive") | ~general.dataset.isin(regular.dataset)]
    parts = [pilot, regular, general, read(root, "access"), read(root, "scaled")]
    for group in ("binarywide", "mixedwide"):
        parts.append(wide_part(read(root, group), "down"))
        for seed in range(3):
            parts.append(read(root, group[0] + "draw" + str(seed)))
    return parts


def exploratory(root, track):
    data = read(root, track)
    keys = KEY + ["mask", "split", "device"]
    native = data[data.method == "native"]
    prior = repair_primary(read(root, "external_primary"), read(root, "boolfix"))
    reference = prior[prior.method == "native"]
    pairs = native.merge(reference, on=keys, validate="one_to_one")
    if len(pairs) != 125 or not np.allclose(pairs.loss_x, pairs.loss_y, rtol=1e-5, atol=1e-6):
        raise ValueError("Unmatched native scores")
    fixed = repair_empty(read(root, "external_fixed"), read(root, "emptyfix"))
    path = root / (track + "-exploration.jsonl")
    # The adaptive slot of the six-arm report is occupied by the new
    # candidate only in this explicitly named exploratory output.
    pd.concat([data.replace({"method": {"staged": "adaptive"}}), fixed], ignore_index=True).to_json(
        path, orient="records", lines=True, double_precision=15
    )
    result = report(path, "holdout")
    result.pop("policy_coverage", None)
    result["exploratory_method"] = track
    return result


def aggregate(root, track):
    if track in ("external_staged", "cheap", "half"):
        return exploratory(root, track)
    if track == "freshpaired":
        data = read(root, "fresh")
        fixed = read(root, "freshfixed")
        path = root / "freshpaired.jsonl"
        pd.concat([data.replace({"method": {"staged": "adaptive"}}), fixed], ignore_index=True).to_json(
            path, orient="records", lines=True, double_precision=15
        )
        result = report(path, "freshpaired")
        result.pop("policy_coverage", None)
        return result
    if track == "affine":
        return affine(root)
    if track == "complete":
        return downstream(root, "complete")
    if track == "replace":
        return replacement(root)
    if track in ("holdout", "external_primary"):
        parts = [repair_primary(read(root, "external_primary"), read(root, "boolfix"))]
        if track == "holdout":
            parts.extend(
                [
                    repair_empty(read(root, "external_fixed"), read(root, "emptyfix")),
                    read(root, "external_oof"),
                ]
            )
    elif track == "regular_policy":
        scores = strict_replay(read(root, "strict"), read(root, "expand_regular_retry"))
        general = read(root, "generalize")
        parts = [scores, general[(general.method == "adaptive") & general.dataset.isin(scores.dataset)]]
    elif track == "extended":
        parts = combined_downstream(root)
    elif track == "inductive_all":
        parts = [
            read(root, group)
            for group in [
                "inductive",
                "inductive_regular",
                "inductive_large",
                "inductive_wide",
            ]
        ]
        parts.extend(wide_part(read(root, g), "recon") for g in ("binarywide", "mixedwide"))
    elif track == "confirm_all":
        parts = [read(root, group) for group in ["confirm", "confirm_rest"]]
        reference = pd.concat([read(root, "numeric"), read(root, "budget")])
        reference = reference[reference.method.isin(["budget", "chained_cached"])]
        key = KEY + ["table", "mask", "method"]
        matches = pd.concat(parts).merge(reference, on=key, validate="one_to_one")
        if len(matches) != 924 or not np.array_equal(matches.nrmse_x, matches.nrmse_y):
            raise ValueError("Warm run did not reproduce quality")
    elif track == "generalize_all":
        parts = [read(root, group) for group in ["hybrid", "generalize"]]
    else:
        raise ValueError(track)
    frame = pd.concat(parts, ignore_index=True)
    path = root / (track + ".jsonl")
    frame.to_json(path, orient="records", lines=True, double_precision=15)
    result = report(path, track)
    if track == "confirm_all":
        result["warm"]["paired_reduction_ci95"] = latency_interval(frame)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "track",
        choices=[
            "numeric",
            "freshpaired",
            "external_staged",
            "cheap",
            "half",
            "replace",
            "complete",
            "affine",
            "downstream",
            "corrected",
            "regular_policy",
            "holdout",
            "external_primary",
            "inductive_all",
            "extended",
            "confirm_all",
            "generalize_all",
        ],
    )
    parser.add_argument("--root", type=Path, default=Path("experiments/runs"))
    args = parser.parse_args()
    if args.track == "numeric":
        result = numeric(args.root)
    elif args.track in ("downstream", "corrected"):
        result = downstream(args.root, args.track == "corrected")
    else:
        result = aggregate(args.root, args.track)
    print(json.dumps(result, indent=2, allow_nan=False))
