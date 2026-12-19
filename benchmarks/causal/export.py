"""Export fetched Studio measurements to compact Markdown tables."""

import argparse
import json
from pathlib import Path

import numpy as np
from diagnostics import diagnostic
from report import join, metrics, paired, summarize
from timing import summary


def read(root: Path, task: str, stage: str) -> dict:
    record = json.loads((root / task / f"{stage}.json").read_text())
    if record["status"] != "ok":
        raise ValueError(task)
    return record


def pct(x):
    return "—" if x is None else f"{100 * x:.1f}"


def table(methods):
    print("|Method|Valid|Accuracy|AUDRC|Top half|Coverage|Risk|Wrong / all|Swap|")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for m, v in methods.items():
        if m == "paired":
            continue
        print(
            "|",
            m,
            "|",
            v["total"] - v["failures"],
            "|",
            "|".join(
                pct(v.get(k))
                for k in (
                    "accuracy",
                    "audrc",
                    "accuracy_half",
                    "coverage",
                    "risk",
                    "wrong_per_case",
                    "swap_consistency",
                )
            ),
            "|",
        )
    print()


def comparison(name, pair):
    if "ci95" in pair:
        lo, hi = pair["ci95"]
        print(
            f"* {name} {100 * pair['delta']:+.1f} pp (95% CI {100 * lo:+.1f} to {100 * hi:+.1f}, {pair['units']} SCMs)"
        )


def export(root: Path):
    print("""# Causilo 1.5 causal direction measurements

The frozen Causilo regressor uses one ensemble member. Synthetic tests use independent context and query samples. These are pairwise direction experiments. No graph-level claim follows.

All quality columns are percentages. Accuracy forces a direction with half credit for ties. AUDRC averages accuracy over retained fractions. Top half retains the most confident half. Coverage uses the method's fixed decision rule. Risk is the error rate among decisions. Wrong / all divides incorrect decisions by all eligible cases. Swap requires a reversed sign and unchanged abstention after refitting. Intervals resample mechanism and seed together, keeping shifts paired. Secondary analyses are exploratory.

## Studio timings

|Job|Device|Elapsed s|Calls|First s|Warm p50 ms|Warm p95 ms|CUDA elapsed s|Peak GiB|Failed %|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|""")
    records = {}
    for task in (
        "A-full-128",
        "A-full-512",
        "B-full-128",
        "B-full-512",
        "MSS-v2-full-128",
        "MSS-v2-full-512",
        "CONF-support",
        "CONF-replication",
        "HYBRID-validation",
        "EXT-all",
    ):
        stage = task.split("-")[0]
        try:
            rec = read(root, task, stage)
        except FileNotFoundError:
            continue
        data = rec["benchmark"]
        records[task] = data
        calls = data.get("calls", [])
        timing = "—|—|—|—|—|—|—"
        if calls:
            p50, p95 = np.percentile([x["seconds"] * 1000 for x in calls[1:]], [50, 95])
            timing = f"{sum(x['predict_calls'] for x in calls)}|{calls[0]['seconds']:.2f}|{p50:.1f}|{p95:.1f}|{sum(x['cuda_elapsed_ms'] for x in calls) / 1000:.1f}|{max(x['peak_bytes'] for x in calls) / 2**30:.2f}|{pct(np.mean([x['failed'] for x in calls]))}"
        print(f"|{task}|{data['device']}|{rec['elapsed_seconds']:.1f}|{timing}|")
    print(
        "\nElapsed time includes Python setup and all method variants within the runner. CUDA event intervals can include idle time. A includes both input orders, all bootstraps and permutation tests. B shares curves between M3 and M4. The matched comparison below uses separate per-pair timers.\n"
    )
    print(
        "### J1 throughput · H100\n\n|Rows|Output|Mode|Warm p50 ms|Warm p95 ms|Tables/s|Max abs difference|\n|---:|---|---|---:|---:|---:|---:|"
    )
    for case in read(root, "J1-v2", "J1")["benchmark"]["throughput"]:
        print(
            f"|{case['n']}|{'Quantiles' if case['quantiles'] else 'Mean'}|{'Batched' if case['batch'] else 'Sequential'}|{1000 * case['warm_p50']:.1f}|{1000 * case['warm_p95']:.1f}|{case['warm_tables_per_second']:.2f}|{case['max_abs_difference']}|"
        )
    print(
        "\nEach measured pass covers four tables. The first cold pass took 10.25 seconds. Five warm passes per setting support a throughput check only.\n"
    )
    for n in (128, 512):
        a = records[f"A-full-{n}"]
        result = summarize(a)
        print(f"## A · n = {n}\n")
        table(result[f"{n}/primary"])
        for name, pair in result[f"{n}/primary"]["paired"].items():
            comparison(name, pair)
        print(
            "\n### Correct forced decisions per 10 seeds\n\n|Mechanism|M0|M1|M2|\n|---|---:|---:|---:|"
        )
        for mech in sorted({r["mechanism"] for r in a["rows"] if not r["control"]}):
            print(
                "|"
                + mech
                + "|"
                + "|".join(
                    str(
                        sum(
                            r["score"] * r["truth"] > 0
                            for r in a["rows"]
                            if r["method"] == m and r["mechanism"] == mech
                        )
                    )
                    for m in ("M0", "M1", "M2")
                )
                + "|"
            )
        print(
            "\nLinear Gaussian control decision rates are "
            + ", ".join(f"{k} {pct(v['coverage'])}%" for k, v in result[f"{n}/control"].items())
            + ".\n"
        )
    for n in (128, 512):
        if f"B-full-{n}" not in records or f"MSS-v2-full-{n}" not in records:
            continue
        b = join(records[f"B-full-{n}"], records[f"MSS-v2-full-{n}"])
        result = summarize(b)
        print(f"## B · n = {n} · cause shifts\n")
        table(result[f"{n}/primary"])
        for name, pair in result[f"{n}/primary"]["paired"].items():
            comparison(name, pair)
        print(
            "\n### Shift sensitivity\n\n|Shift|M3 accuracy|M4 accuracy|KCI soft accuracy|M3 coverage|M4 coverage|KCI soft coverage|\n|---|---:|---:|---:|---:|---:|---:|"
        )
        for shift in ("mean", "variance", "distribution", "none", "noise", "function", "both"):
            group = result[f"{n}/shift-{shift}"]
            print(
                "|"
                + shift
                + "|"
                + "|".join(
                    pct(group[m][k])
                    for k in ("accuracy", "coverage")
                    for m in ("M3", "M4", "MSS-KCI-soft")
                )
                + "|"
            )
        print(
            "\nNo shift is a negative control. Function and noise shifts violate conditional invariance. Joint shifts also violate sparsity.\n\n### Support and ablations\n"
        )
        d = diagnostic(b["rows"])["cause"]
        table({k: v for k, v in d.items() if k.startswith(("M3-", "M4-", "recovery"))})
        print(
            "Common and outside use the intersection of observed context input ranges and its complement. Empty strata are omitted. Agreement requires both target environments to give the same direction beyond the threshold. Relative divides excess by own-environment loss. Recovery compares sustained recovery counts.\n"
        )
    if "CONF-support" in records:
        rows = records["CONF-support"]["rows"]
        print("## Independent confirmation · n = 128 · seeds 10–29\n")
        for group in ("cause", "none", "function"):
            part = [
                r
                for r in rows
                if ("cause" if not r["control"] and not r["assumption_violation"] else r["shift"])
                == group
            ]
            print(f"### {group}\n")
            table(
                {
                    m: metrics([r for r in part if r["method"] == m])
                    for m in ("M3-all", "M3-directional", "M3-shared", "MSS-KCI-soft")
                }
            )
            if group == "cause":
                for m in ("M3-directional", "M3-shared", "M3-all"):
                    comparison(m + " vs MSS-KCI-soft", paired(part, m, "MSS-KCI-soft"))
                print()
    if "CONF-replication" in records:
        rows = records["CONF-replication"]["rows"]
        print("## Independent replication · seeds 200–299\n")
        methods = ("M3-all", "M3-directional", "M3-shared", "M3-half", "MSS-KCI-soft")
        table({m: metrics([r for r in rows if r["method"] == m]) for m in methods})
        for m in ("M3-directional", "M3-half", "M3-shared", "M3-all"):
            comparison(m + " vs MSS-KCI-soft", paired(rows, m, "MSS-KCI-soft"))
        print(
            "\nM3-half uses 64 context and 64 test rows per environment. Its reference uses 128 of each. The directional mask uses each regression's input range. The shared mask uses the same query rows in both directions.\n"
        )
    if "HYBRID-validation" in records:
        rows = records["HYBRID-validation"]["rows"]
        print("## Cross-fitted environment information · seeds 300–399\n")
        part = [r for r in rows if not r["control"] and not r["assumption_violation"]]
        methods = (
            "M3-directional",
            "G8",
            "M3-G8",
            "MSS-KCI-soft",
            "MSS-KCI-hard",
            "MSS-FisherZ-soft",
            "MSS-FisherZ-hard",
        )
        for m in methods:
            keys = {(r["mechanism"], r["shift"], r["seed"]) for r in part if r["method"] == m}
            if len(keys) != 1500 or sum(r["method"] == m for r in part) != 1500:
                raise ValueError("Incomplete hybrid grid")
        table({m: metrics([r for r in part if r["method"] == m]) for m in methods})
        for m in ("MSS-KCI-soft", "M3-directional", "G8"):
            comparison("M3-G8 vs " + m, paired(part, "M3-G8", m))
        print(
            "\n|Shift|M3|G8|M3-G8|KCI soft|M3-G8 coverage|M3-G8 risk|\n|---|---:|---:|---:|---:|---:|---:|"
        )
        for shift in ("mean", "variance", "distribution", "none", "function"):
            scores = [
                metrics([r for r in rows if r["method"] == m and r["shift"] == shift])
                for m in methods[:4]
            ]
            print(
                "|"
                + shift
                + "|"
                + "|".join(pct(v["accuracy"]) for v in scores)
                + "|"
                + pct(scores[2]["coverage"])
                + "|"
                + pct(scores[2]["risk"])
                + "|"
            )
        print(
            "\nG8 is the difference in two-fold environment prediction gains. The combined rule adds G8 to directional M3. No-shift and function diagnostics use seeds 300–319 only. Each group includes the same information for all methods.\n"
        )
    if "EXT-all" in records:
        data = records["EXT-all"]
        print("## External in-sample evaluation\n\n|Group|Pairs|Accuracy|AUDRC|\n|---|---:|---:|---:|")
        for k, v in data["groups"].items():
            print(f"|{k}|{v['pairs']}|{pct(v['accuracy'])}|{pct(v['audrc'])}|")
        print(
            f"|Macro|{sum(g['pairs'] for g in data['groups'].values())}|{pct(data['macro']['accuracy'])}|{pct(data['macro']['audrc'])}|"
        )
        rows = [json.loads(line) for line in (root / "EXT-all" / "pairs.jsonl").read_text().splitlines()]
        print(
            "\nBandwidth fallback affected",
            sum(bool(r["bandwidth_fallback"]) for r in rows),
            "pair. The fallback uses an evenly spaced subsample when the first 100 values are constant.\n",
        )
    timings = []
    for task in ("MATCH-all", "SINGLE-control"):
        if not (root / task / "timing.jsonl").exists():
            continue
        single = task == "SINGLE-control"
        report = summary(root / task, root / "EXT-all", single)
        timings.append(task)
        label = "Stratified control · 1 vs 1" if single else "Default comparison · 1 vs 8"
        print(f"## {label} · {report['pairs']} pairs\n")
        print("|Model|Accuracy %|AUDRC %|Top half %|Total s|First pair s|Warm p50 s|Warm p95 s|")
        print("|---|---:|---:|---:|---:|---:|---:|---:|")
        for key, name in (("causilo", "Causilo 1.5"), ("reference", "TabPFN-3")):
            v = report[key]
            print(
                f"|{name}|{100 * v['accuracy']:.2f}|{100 * v['audrc']:.2f}|{100 * v['half']:.2f}|{v['total']:.2f}|{v['cold']:.2f}|{v['warm'][0]:.3f}|{v['warm'][1]:.3f}|"
            )
        print(
            f"\nCausilo minus TabPFN-3 accuracy {100 * report['delta']:+.2f} pp (95% interval {100 * report['delta_ci'][0]:+.2f} to {100 * report['delta_ci'][1]:+.2f}). Speed ratio {report['speedup']:.2f}× (95% interval {report['speedup_ci'][0]:.2f} to {report['speedup_ci'][1]:.2f}). Intervals resample paired benchmark groups 5,000 times.\n"
        )
        if single:
            print(
                "Each fitted ensemble had one member. The control uses ten pairs per group selected by a frozen hash. The interval describes group composition and includes cold-start variability across sampled groups.\n"
            )
        else:
            print(
                "This job records configured ensemble sizes only. Both providers use the same GPU within this job. Timings include fit, prediction and blocked HSIC in both directions. They exclude provisioning.\n"
            )
        if not single:
            print(
                "Each Causilo pair score exactly matched the independent run 14498. Each row below shows Causilo then TabPFN-3. The weighted top half rounds up.\n"
            )
            print("|Group|Accuracy %|AUDRC %|Top half %|Seconds|\n|---|---:|---:|---:|---:|")
            for name, g in report["causilo"]["groups"].items():
                other = report["reference"]["groups"][name]
                cells = [
                    f"{100 * g[k]:.2f} / {100 * other[k]:.2f}" for k in ("accuracy", "audrc", "half")
                ]
                print(f"|{name}|" + "|".join(cells) + f"|{g['seconds']:.2f} / {other['seconds']:.2f}|")
            print()
    print("## Request ledger\n\n|Task|Studio ID|Request ID|Revision|\n|---|---|---|---|")
    for task in ["J0-v3", "J1-v2", "A-v2", "B-v2", *records, *timings]:

        def field(key, suffix):
            return next(
                x.split()[-1]
                for x in (root / f"{task}.{suffix}").read_text().splitlines()
                if x.startswith(key)
            )

        print(
            f"|{task}|{field('Job ID', 'submit')}|{field('Request ID', 'submit')}|{field('Commit', 'preview')[:12]}|"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    export(parser.parse_args().root)
