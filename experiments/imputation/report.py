"""Summarize one immutable pilot. Oracle estimates are descriptive only."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RECORD_CONTROLS = (
    "exclude_down",
    "complement_down",
    "leaf_down",
    "kernel_down",
    "probit_down",
    "scale_down",
    "marginal_down",
    "readout_down",
    "selection_down",
)


def interval(series):
    values = series.groupby(level="dataset").mean().dropna().to_numpy()
    if not len(values):
        return None
    means = np.random.default_rng(42).choice(values, (10000, len(values))).mean(axis=1)
    return dict(
        n=len(values),
        mean=float(values.mean()),
        ci95=np.quantile(means, [0.025, 0.975]).tolist() if len(values) > 1 else None,
    )


def calibration_report(raw):
    if "variants" not in raw:
        return {}
    rows = []
    for r in raw.dropna(subset=["variants"]).itertuples():
        for name, metrics in r.variants.items():
            rows.append(dict(dataset=r.dataset, shift=r.shift, seed=r.seed, method=name, **metrics))
    if not rows:
        return {}
    data = pd.DataFrame(rows)
    if data.duplicated(["dataset", "shift", "seed", "method"]).any():
        raise ValueError("Duplicate record")
    return {
        f"{method}-{shift}": dict(
            n=len(group), **{m: interval(group.set_index("dataset")[m]) for m in ["nrmse", "accuracy"]}
        )
        for (method, shift), group in data.groupby(["method", "shift"])
    }


def report(path, track):
    if track == "response_down":
        track = "scale_down"
    raw = pd.read_json(path, lines=True)
    if track in ("differences", "differences_extra", "partition_peer", "lift_down"):
        return dict(
            rows=len(raw),
            expected={"differences": 12, "differences_extra": 8, "partition_peer": 20, "lift_down": 20}[
                track
            ],
            measured=int(raw.get("variants", pd.Series(dtype=object)).notna().sum()),
            preserved=int(raw.method.eq("preserve").sum()),
        )
    if track == "early":
        return dict(
            rows=len(raw),
            expected_cases=12,
            preserved=int(raw.method.eq("preserve").sum()),
            measured=int(raw.get("loss", pd.Series(dtype=float)).count()),
        )
    if track == "branch_warm" or track in {f"panel_warm{i}" for i in range(4)}:
        return dict(
            rows=len(raw),
            expected=32 if track == "branch_warm" else 136,
            success=int(raw.get("loss", pd.Series(dtype=float)).notna().sum()),
        )
    fresh = track in ("fresh", "freshfixed", "freshpaired")
    if fresh:
        track = {"fresh": "external_staged", "freshfixed": "external_fixed", "freshpaired": "holdout"}[
            track
        ]
    if track in ("cheap", "half"):
        track = "external_staged"
    if track in (
        "overlap",
        "packed",
        "sparse_warm",
        "jointpool",
        "streams",
        "isolated",
        "blocktime",
        "matchtime",
        "calendar_warm",
        "guardtime",
        "tall_warm",
        "tall_async",
    ):
        return dict(
            rows=len(raw),
            expected=24
            if track in ("calendar_warm", "guardtime")
            else 26
            if track == "blocktime"
            else 18
            if track in ("tall_warm", "tall_async")
            else 128,
            success=int(raw.get("loss", pd.Series(dtype=float)).notna().sum()),
        )
    if track in ("targeted", "pair", "tilt", "reverse", "sparse_down"):
        return dict(
            rows=len(raw),
            expected=192,
            preserved=int(raw.get("replay", pd.Series(dtype=object)).notna().sum())
            if track == "sparse_down"
            else int(raw.method.eq("preserve").sum()),
            measured=int(raw.get("variants", pd.Series(dtype=object)).notna().sum()),
        )
    if track == "protected":
        return dict(
            rows=len(raw),
            expected=60,
            success=int(raw.get("variants", pd.Series(dtype=object)).notna().sum()),
        )
    if track == "transfer":
        return dict(
            rows=len(raw), expected=350, measured=int(raw.get("loss", pd.Series(dtype=float)).count())
        )
    if track in (
        "consensus_down",
        "em_down",
        "specialized_down",
        "blockpeer_down",
        "second_down",
        "matches_down",
        *RECORD_CONTROLS,
        "arithmetic_down",
        "dropout_down",
    ):
        return dict(
            rows=len(raw),
            expected=192,
            measured=int(raw.get("variants", pd.Series(dtype=object)).notna().sum()),
            replayed=int(
                raw.get("replay", pd.Series(dtype=object))
                .eq(
                    "record_match"
                    if track in RECORD_CONTROLS
                    else "projected_peer"
                    if track == "matches_down"
                    else "prior_down"
                )
                .sum()
            ),
        )
    if track in (
        "screen_wide",
        "screen_extension",
        "wide_peer",
        "tall_peer",
        "tall_repair",
        "ordered_peer",
        "tall_match",
        "tall_full",
    ):
        return dict(
            rows=len(raw),
            expected={
                "wide_peer": 8,
                "screen_wide": 8,
                "screen_extension": 32,
                "tall_peer": 30,
                "tall_repair": 6,
                "ordered_peer": 30,
                "tall_match": 30,
                "tall_full": 30,
            }[track],
            success=int(raw.get("variants", pd.Series(dtype=object)).notna().sum()),
        )
    if track in ("mixed_boost", "mixed_dense"):
        return dict(
            rows=len(raw),
            expected=1,
            successful=int(raw.get("variants", pd.Series(dtype=object)).notna().sum()),
        )
    if track in (
        "latent_down",
        "residual_down",
        "donor_down",
        "bag_down",
        "subgroup_down",
        "contrast_down",
        "evidence_down",
        "disjoint_down",
        "companion_down",
        "dual_down",
        "geometry_down",
        "basis_down",
        "prior_down",
        "cover_down",
    ):
        return dict(
            rows=len(raw),
            expected=192,
            success=int(raw.get("variants", pd.Series(dtype=object)).notna().sum()),
        )
    if track == "context_shift":
        return dict(
            rows=len(raw),
            expected=200,
            conditions=len(raw.drop_duplicates(["dataset", "seed", "shift"])),
            counts=raw.method.value_counts().to_dict(),
            errors=int(raw.get("error", pd.Series(dtype=object)).notna().sum()),
        )
    if track in (
        "boundedbinary",
        "boundedmixed",
        "boostmixed",
        "guardmixed",
        "projectbinary",
        "reversebinary",
    ):
        done = raw[raw.get("error", pd.Series(index=raw.index, dtype=object)).isna()]
        return dict(
            rows=len(raw),
            expected_per_method={"guardmixed": 3, "projectbinary": 3, "reversebinary": 9}.get(track, 12),
            coverage=done.method.value_counts().to_dict(),
        )
    if track in (
        "frozen_group",
        "recover_group",
        "rank_sample",
        "frozen_peer",
        "frozen_special",
        "frozen_dropout",
        "frozen_block",
        "frozen_matches",
        "calendar_peer",
        "selection_extra",
        "frozen_tall",
        "frozen_consensus",
        "risk_external",
        "peer_external",
        "calendar_external",
    ):
        return dict(
            rows=len(raw),
            expected={
                "frozen_group": 650,
                "frozen_peer": 650,
                "frozen_special": 650,
                "frozen_dropout": 650,
                "frozen_block": 650,
                "frozen_matches": 650,
                "calendar_peer": 648,
                "selection_extra": 624,
                "frozen_tall": 650,
                "frozen_consensus": 650,
                "risk_external": 210,
                "peer_external": 218,
                "calendar_external": 210,
                "recover_group": 8,
                "rank_sample": 200,
            }[track],
            measured=int(
                raw.get(
                    "variants"
                    if track
                    in (
                        "frozen_block",
                        "frozen_matches",
                        "calendar_peer",
                        "selection_extra",
                        "frozen_dropout",
                        "frozen_tall",
                        "frozen_special",
                        "frozen_consensus",
                        "risk_external",
                    )
                    else "loss",
                    pd.Series(dtype=float),
                ).count()
            ),
            preserved=int(raw.method.eq("preserve").sum()),
        )
    if track == "stratify":
        return dict(
            rows=len(raw), expected=90, success=int(raw.get("nrmse", pd.Series(dtype=float)).count())
        )
    if track in ("familiar", "reorder"):
        return dict(
            rows=len(raw),
            expected=288,
            success=raw.dropna(subset=["loss"]).method.value_counts().to_dict() if "loss" in raw else {},
        )
    if track == "router":
        return dict(
            rows=len(raw),
            expected=850,
            successful=int(raw.reindex(columns=["loss", "replay"]).notna().any(axis=1).sum()),
        )
    if track == "shortcut":
        return dict(
            rows=len(raw),
            expected=8,
            successful=int(raw.get("loss", pd.Series(dtype=float)).notna().sum()),
        )
    if track in (
        "joint",
        "conditional",
        "neighborhood",
        "compact",
        "denoise",
        "association",
        "selective",
        "tuned",
        "interaction",
        "propagate",
        "reciprocal",
    ):
        return dict(
            rows=len(raw),
            expected=2,
            successful=int(raw.get("variants", pd.Series(dtype=object)).notna().sum()),
        )
    if track in ("projsmall", "projlarge", "projwide"):
        n = {"projsmall": 300, "projlarge": 84, "projwide": 24}[track]
        values = raw.get("projected", pd.Series(dtype=float))
        return dict(
            rows=len(raw), expected=n, successful=int(values.count()), changed=int((values > 0).sum())
        )
    if track.startswith(("bdraw", "mdraw")):
        expected = 9 if track.endswith("0") else 8
        ok = raw.loss.notna().sum() if "loss" in raw else 0
        return dict(rows=len(raw), expected_per_method=expected, coverage=dict(multiple=int(ok)))
    if track in (
        "calibration",
        "ablation",
        "features",
        "links",
        "peer",
        "peerfix",
        "latent_open",
        "residual_open",
        "repeated_open",
        "subgroup_open",
        "contrast_open",
        "evidence_open",
        "disjoint_open",
        "companion_open",
        "guard_open",
        "precision_open",
        "transport_open",
        "geometry_open",
        "basis_open",
        "em_open",
        "mixed_open",
        "gaussian_open",
        "dependence_open",
        "frequency_open",
        "arithmetic_open",
        "moments_open",
        "mutual_open",
        "corroborated_open",
        "joined_open",
        "dependencies_open",
        "reliability_open",
        "local_open",
        "reconcile_open",
        "refined_open",
        "cross_open",
        "allocation_open",
        "shared_open",
        "weak_open",
        "rare_open",
        "exclude_open",
        "widths_open",
        "compact_iqr_open",
        "lean_open",
        "kernel_open",
        "probit_open",
        "normalized_open",
        "risk_cap_open",
        "cap64_open",
        "modules_open",
        "envelope_open",
        "marginal_open",
        "readout_open",
        "differences_open",
        "bands_open",
        "lift_open",
        "partition_open",
        "focused_open",
        "duel_open",
        "ordinal_open",
        "codes_open",
        "single_open",
        "repetition_open",
        "support_open",
        "hierarchy_open",
        "tails_open",
    ):
        return dict(
            rows=len(raw),
            successful=int(raw.get("variants", pd.Series(dtype=object)).notna().sum()),
            expected=90,
            variants=calibration_report(raw),
        )
    expected = {
        "rq1": 122,
        "missbench": 32,
        "warm": 32,
        "confirm": 32,
        "confirm_rest": 430,
        "confirm_all": 462,
        "generalize_all": 850,
        "gate": 128,
        "hybrid": 200,
        "capacity": 200,
        "binarywide": 25,
        "mixedwide": 25,
        "confidence": 200,
        "blend": 200,
        "binarycheck": 1,
        "affine": 200,
        "additional": 84,
        "replace": 200,
        "generalize": 650,
        "corrected": 200,
        "regular_policy": 425,
        "specialist": 128,
        "remaining": 430,
        "numeric": 462,
        "budget": 462,
        "tabimpute": 462,
        "fast": 90,
        "inductive": 96,
        "inductive_all": 408,
        "inductive_regular": 204,
        "inductive_large": 84,
        "inductive_wide": 2,
        "inductive_other": 22,
        "rq2": 128,
        "supplement": 128,
        "full_baseline": 552,
        "extended": 850,
        "expand_pilot": 84,
        "expand_regular": 425,
        "expand_large": 175,
        "access": 25,
        "scaled": 150,
        "expand_wide": 50,
        "holdout": 120,
        "external_primary": 120,
        "boolfix": 20,
        "emptyfix": 10,
        "external_staged": 120,
        "external_fixed": 120,
        "external_oof": 120,
    }[track]
    if fresh:
        expected = 85
    downstream = track.startswith("expand_") or track in (
        "rq2",
        "access",
        "scaled",
        "corrected",
        "regular_policy",
        "extended",
        "holdout",
        "supplement",
    )
    methods = (
        ["native", "median", "indicator", "pr12", "multiple"]
        if downstream
        else ["median", "pr12", "observed", "tabsil", "missforest", "mice"]
    )
    if track == "numeric":
        methods = ["chained_cached", "batch1", "batch8", "tabimpute", "matrixformer_plus"]
    if track == "budget":
        methods = ["budget"]
    if track == "tabimpute":
        methods = ["tabimpute"]
    if track == "supplement":
        methods = ["augmented", "multiple"]
    if track.startswith("inductive"):
        methods = ["median", "pr12", "observed"]
    if track == "remaining":
        methods = ["tabsil", "missforest", "mice"]
    if track == "additional":
        methods = ["batch_raw", "batch_thin"]
    if track in ("binarywide", "mixedwide"):
        methods = ["indicator", "augmented", "median", "pr12", "observed"]
    if track == "binarycheck":
        methods = ["observed", "reuse", "draw"]
    if track == "affine":
        methods = ["affine"]
    if track == "blend":
        methods = ["blend"]
    if track == "confidence":
        methods = ["cal_native", "cal_adaptive"]
    if track == "replace":
        methods = ["replace"]
    if track == "capacity":
        methods = ["native4", "hybrid4", "native8", "hybrid8"]
    if track == "specialist":
        methods = ["specialist", "native4", "specialist4"]
    if track in ("external_fixed", "emptyfix"):
        methods = ["median", "indicator", "pr12", "multiple"]
    if track == "external_oof":
        methods = ["policy", "batch_raw", "batch_thin"]
    if track in (
        "hybrid",
        "generalize",
        "generalize_all",
        "external_primary",
        "boolfix",
        "external_staged",
    ):
        methods = ["native", "staged" if track == "external_staged" else "adaptive"]
    if track == "gate":
        methods = ["native", "gate"]
    if track in ("confirm", "confirm_rest", "confirm_all"):
        methods = ["chained_cached", "budget"]
    if track == "warm":
        methods = ["chained_cached", "batch1", "batch8"]
    if track == "fast":
        methods = ["batch1", "batch8"]
    if track == "full_baseline":
        methods = ["median"]
    result = {"rows": len(raw), "expected_per_method": expected, "coverage": dict.fromkeys(methods, 0)}
    if "method" not in raw:
        return result
    if track == "holdout" or track.startswith("external_"):
        df_overlap = raw.dataset.astype(str).isin(["46", "46.0"])
        result["excluded_splice_rows"] = int(df_overlap.sum())
        raw = raw[~df_overlap]
    key = ["dataset", "shift", "seed"]
    df = raw.dropna(subset=["method"]).copy()
    if df.duplicated(key + ["method"]).any():
        raise ValueError("Duplicate method record")
    for k in ["mask", "split", "table"]:
        if k in df and df.groupby(key)[k].nunique().max() > 1:
            raise ValueError("Mismatched " + k)
    if track in ("extended", "holdout") or "policy" in df.method.values:
        rows = df[df.method == "policy"]
        ok = rows.loss.notna().sum() if "loss" in rows else 0
        result["policy_coverage"] = dict(
            expected=expected,
            recorded=len(rows),
            successful=int(ok),
            failed=int(len(rows) - ok),
            missing=expected - len(rows),
        )
    if "error" in df:
        df = df[df.error.isna()]
    if "scorable" in df:
        df = df[df.scorable.isna() | df.scorable.eq(True)]
    if df.empty:
        return result
    result["coverage"].update(df.method.value_counts().to_dict())
    if track in ("binarywide", "mixedwide"):
        result["expected_by_method"] = dict(indicator=25, augmented=25, median=28, pr12=28, observed=11)
        result.pop("expected_per_method")
        return result
    if "seconds" in df:
        result["elapsed_s"] = float(df.seconds.sum())
        result["p95_s_including_setup"] = df.groupby("method").seconds.quantile(0.95).to_dict()
    if track in (
        "warm",
        "gate",
        "hybrid",
        "generalize",
        "generalize_all",
        "external_primary",
        "external_staged",
        "boolfix",
        "confirm",
        "confirm_rest",
        "confirm_all",
    ):
        timings = (
            df.pivot(index=key, columns="method", values="warm_seconds")
            .reindex(columns=methods)
            .dropna()
        )
        if not timings.empty:
            samples = {m: np.asarray(timings[m].tolist(), float) for m in methods}
            if any(
                a.shape != (len(timings), 20) or not np.isfinite(a).all() or np.min(a) <= 0
                for a in samples.values()
            ):
                raise ValueError("Expected 20 finite positive timings per method and condition")
            p95 = {m: float(np.quantile(a, 0.95)) for m, a in samples.items()}
            result["warm"] = dict(
                paired=len(timings),
                pooled_p95=p95,
                reduction={m: 1 - p95[m] / p95[methods[0]] for m in methods},
                mean_condition_p95={
                    m: interval(pd.Series(np.quantile(a, 0.95, axis=1), index=timings.index))
                    for m, a in samples.items()
                },
            )
    if track.startswith("inductive"):
        for m in ("nrmse", "macro_f1", "accuracy"):
            if m not in df:
                continue
            paired = df.pivot(index=key, columns="method", values=m).reindex(columns=methods).dropna()
            if not paired.empty:
                means = paired.groupby(level="dataset").mean().mean()
                result["paired_" + m] = dict(
                    pairs=len(paired),
                    means=means.to_dict(),
                    delta=interval(paired.observed - paired.pr12),
                    relative_gain=float(1 - means.observed / means.pr12)
                    if m == "nrmse" and means.pr12
                    else None,
                )
    if track == "numeric":
        p = df.pivot(index=key, columns="method", values="nrmse").reindex(columns=methods).dropna()
        if not p.empty:
            fixed = p[["chained_cached", "tabimpute", "matrixformer_plus"]].mean().idxmin()
            result["numeric_summary"] = dict(
                paired=len(p),
                fixed=fixed,
                means=p.mean().to_dict(),
                delta_vs_fixed={m: interval(p[m] - p[fixed]) for m in p},
            )
    if track in ("external_fixed", "external_oof", "emptyfix"):
        return result
    if track in (
        "gate",
        "hybrid",
        "generalize",
        "generalize_all",
        "external_primary",
        "boolfix",
        "external_staged",
    ):
        p = (
            df[df["shift"] != "original-original"]
            .pivot(index=key, columns="method", values="loss")
            .reindex(columns=methods)
            .dropna()
        )
        if not p.empty:
            ratio = p[methods[1]] / p.native.replace(0, np.nan)
            result["gain"] = interval(1 - ratio)
            result["harm_over_1pct"] = float((ratio.dropna() > 1.01).mean())
            result["harm_over_5pct"] = float((ratio.dropna() > 1.05).mean())
            result["dataset_win_rate"] = float(
                (ratio.groupby(level="dataset").mean().dropna() < 1).mean()
            )
        return result
    if track == "capacity":
        p = (
            df[df["shift"] != "original-original"]
            .pivot(index=key, columns="method", values="loss")
            .reindex(columns=methods)
            .dropna()
        )
        for size in ("4", "8"):
            rel = p["hybrid" + size] / p["native" + size].replace(0, np.nan)
            result[size] = dict(
                gain=interval(1 - rel), paired=int(rel.count()), harm_over_1pct=int((rel > 1.01).sum())
            )
        return result
    if track in ("supplement", "specialist"):
        return result
    if downstream:
        for shift, part in [
            ("all_corrupted", df[df["shift"] != "original-original"]),
            *df.groupby("shift"),
        ]:
            p = part.pivot(index=key, columns="method", values="loss").reindex(columns=methods).dropna()
            p = p[p.native > 0]
            if p.empty:
                continue
            ratios = p.div(p.native, axis=0)
            fixed = ratios.groupby(level="dataset").mean().mean().idxmin()
            oracle = p.min(axis=1)
            for label in (
                "policy",
                "known_shift",
                "batch_raw",
                "batch_thin",
                "gate",
                "adaptive",
                "specialist",
                "native4",
                "specialist4",
                "augmented",
                "qdmac_causilo",
            ):
                if label in part.method.values:
                    candidate = part[part.method == label].set_index(key).loss.reindex(p.index)
                    if candidate.notna().any():
                        ratios[label] = candidate / p.native
            expanded = ratios.copy()
            extra = [k for k in ("adaptive", "augmented") if k in expanded and expanded[k].notna().all()]
            best = expanded[methods + extra].min(axis=1)
            result[shift] = dict(
                expanded_methods=methods + extra,
                expanded_oracle_vs_native=interval(1 - best),
                expanded_regret={
                    m: interval((expanded[m] - best) / best.replace(0, np.nan)) for m in expanded
                },
                expanded_zero_best=int((best == 0).sum()),
                paired=len(p),
                posthoc_fixed=fixed,
                oracle_vs_native=interval(1 - oracle / p.native),
                oracle_vs_fixed=interval(1 - oracle / p[fixed].replace(0, np.nan)),
                gains={m: interval(1 - ratios[m]) for m in ratios},
                valid_pairs=ratios.count().to_dict(),
                gain_vs_fixed={
                    m: interval(1 - ratios[m] / ratios[fixed].replace(0, np.nan)) for m in ratios
                },
                regret={
                    m: interval((ratios[m] * p.native - oracle) / oracle.replace(0, np.nan))
                    for m in ratios
                },
                excluded_zero_best={m: int(((oracle == 0) & ratios[m].notna()).sum()) for m in ratios},
                dataset_win_rate={
                    m: float((ratios[m].groupby(level="dataset").mean().dropna() < 1).mean())
                    for m in ratios
                },
                regret_native_units={m: interval(ratios[m] - oracle / p.native) for m in ratios},
                win_rate=(ratios < 1).where(ratios.notna()).mean().to_dict(),
                harm_over_5pct=(ratios > 1.05).where(ratios.notna()).mean().to_dict(),
                harm_over_1pct=(ratios > 1.01).where(ratios.notna()).mean().to_dict(),
            )
    else:
        for shift, part in df.groupby("shift"):
            result[shift] = {}
            for metric in ["nrmse", "accuracy", "macro_f1"]:
                if metric not in part:
                    continue
                p = part.pivot(index=key, columns="method", values=metric)
                result[shift][metric] = {m: interval(p[m]) for m in p}
                if "pr12" in p:
                    result[shift][metric + "_minus_pr12"] = {m: interval(p[m] - p.pr12) for m in p}
    return result


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1]), sys.argv[2]), indent=2, allow_nan=False))
