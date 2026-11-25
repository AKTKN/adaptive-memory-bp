"""Primary frozen evaluation, and independent XYZ / paper-condition experiments."""

import argparse
import copy
from dataclasses import replace
import os
from pathlib import Path
import time
import numpy as np
import pandas as pd

from .bb_io import config, locked, prepare, read, dump, cpus, native, batches
from .bb_predict import relay, tempo, native_family, pack
from .bb_train import fit
from .bb_analysis import readout, row_views
from .native import Policy
from .bb_graph import sha256


def model_list(root):
    return [Policy(**m) for m in read(root / "bank.json")]


def reference_views(cfg, root, split):
    out = {}
    for name, recipe in cfg["comparison"]["relay_recipes"].items():
        if recipe[0] + recipe[1] * recipe[2] > cfg["max_iter"]:
            raise ValueError("Reference exceeds common budget")
        out[name] = np.load(relay(cfg, root, split, name, recipe), mmap_mode="r")
    cap = cfg["comparison"]["tempo_cap"]
    if cap != cfg["max_iter"]:
        raise ValueError("TEMPO comparison cap must match main budget")
    out["tempo"] = np.load(tempo(cfg, root, split, "tempo", cap), mmap_mode="r")
    return out


def verify_kernel(cfg, root):
    n = min(1024, cfg["shots"]["validation"])
    cap = cfg["max_iter"]
    gamma = cfg["comparison"]["relay_gamma0"]
    x = next(batches(root, "validation", n, n))[1]
    ours = pack(native(cfg, root).run(x, Policy("verification", "fixed", gamma)))
    filename = relay(cfg, root, "validation", "fixed_verification", [cap, 0, 1, 1], n)
    mismatches = int(np.count_nonzero(ours != np.load(filename)))
    dump(
        root / "kernel_verification.json",
        dict(shots=n, source="validation", gamma=gamma, cap=cap, different=mismatches),
    )
    if mismatches:
        raise ArithmeticError(
            "Fixed-strength kernel disagrees with the upstream implementation"
        )


def validate(cfg, root):
    verify_kernel(cfg, root)
    sel = pd.DataFrame(read(root / "selections.json"))
    policies = model_list(root)
    ids = sorted(sel.policy.unique())
    native_family(cfg, root, "validation", ids, "validation_models", policies)
    views = row_views(root, "validation_models")
    results, _ = readout(root, "validation", views)
    results = results.rename(columns={"model": "policy"})
    results.to_csv(root / "validation_metrics.csv", index=False)
    curves = sel.drop(columns="counts").merge(results.drop(columns="n"), on="policy")
    curves.to_csv(root / "validation_curve.csv", index=False)
    full = curves[(curves.rep == 0) & (curves.n == cfg["train_sizes"][-1])]
    final = full.sort_values(["failed", "mean_iter", "policy"])
    chosen = final[
        final.family.isin(["smooth4", "smooth9", "add4_additive", "add9_additive"])
    ]
    refs, _ = readout(root, "validation", reference_views(cfg, root, "validation"))
    refs.to_csv(root / "validation_references.csv", index=False)
    primary = chosen.iloc[0].family
    ref = (
        refs[refs.model.str.startswith("relay1")]
        .sort_values(["failed", "mean_iter", "model"])
        .iloc[0]
        .model
    )
    freeze = dict(
        primary=primary,
        ref=ref,
        families=dict(zip(final.family, map(int, final.policy))),
        curves={
            family: {
                str(r.n): int(r.policy)
                for r in sel[(sel.family == family) & (sel.rep == 0)].itertuples()
            }
            for family in sorted(final.family)
        },
        bank_hash=sha256(root / "bank.json"),
        scientific_hash=sha256(root / "experiment.json"),
        selections_hash=sha256(root / "selections.json"),
        graph_hash=sha256(root / "graph.json"),
    )
    dump(root / "freeze.json", freeze)
    print("Frozen:", primary, freeze["families"][primary], "vs", ref, flush=True)


def frozen(root):
    f = read(root / "freeze.json")
    for key, file in (
        ("bank_hash", "bank.json"),
        ("scientific_hash", "experiment.json"),
        ("selections_hash", "selections.json"),
        ("graph_hash", "graph.json"),
    ):
        if f[key] != sha256(root / file):
            raise ValueError("Frozen input changed: " + file)
    return f


def test(cfg, root):
    f = frozen(root)
    models = model_list(root)
    curve = f["curves"]
    ids = sorted(set(i for cell in curve.values() for i in cell.values()))
    native_family(cfg, root, "test", ids, "test_models", models)
    v = row_views(root, "test_models")
    ref = reference_views(cfg, root, "test")
    full = {fam: v[i] for fam, i in f["families"].items()}
    for n, i in curve[f["primary"]].items():
        full["N" + n] = v[i]
    met, paired = readout(root, "test", {**full, **ref}, f["primary"])
    met.to_csv(root / "test_metrics.csv", index=False)
    paired.to_csv(root / "paired.csv", index=False)
    by_id, _ = readout(root, "test", v)
    by_id = by_id.set_index("model")
    cv = pd.read_csv(root / "validation_curve.csv")
    rows = []
    for fam, ns in curve.items():
        for n, i in ns.items():
            scores = cv[(cv.family == fam) & (cv.n == int(n))]
            m = by_id.loc[i]
            rows.append(
                dict(
                    family=fam,
                    n=int(n),
                    policy=i,
                    val_mean_pct=scores.fail_pct.mean(),
                    val_min_pct=scores.fail_pct.min(),
                    val_max_pct=scores.fail_pct.max(),
                    val_invalid_mean_pct=scores.invalid_pct.mean(),
                    val_iter_mean=scores.mean_iter.mean(),
                    test_pct=m.fail_pct,
                    test_invalid_pct=m.invalid_pct,
                    test_wrong_pct=m.wrong_valid_pct,
                    test_mean_iter=m.mean_iter,
                    test_p95=int(m.p95),
                    test_p99=int(m.p99),
                )
            )
    pd.DataFrame(rows).to_csv(root / "learning_curve.csv", index=False)
    # Pointwise paired-score equivalence to the full-data policy at the prespecified margin.
    sizes = cfg["train_sizes"]
    ordered = paired.set_index("other")
    margin = cfg["comparison"]["practical_margin_pp"]
    equiv = [
        bool(
            ordered.at["N" + str(n), "lo95_pp"] >= -margin
            and ordered.at["N" + str(n), "hi95_pp"] <= margin
        )
        for n in sizes
    ]
    ids = [curve[f["primary"]][str(n)] for n in sizes]
    dump(
        root / "saturation.json",
        dict(
            family=f["primary"],
            margin_pp=margin,
            first_all_later_equivalent=next(
                n for j, n in enumerate(sizes) if all(equiv[j:])
            ),
            first_same_policy_through_end=next(
                n for j, n in enumerate(sizes) if len(set(ids[j:])) == 1
            ),
            train_sizes=sizes,
            policy_ids=ids,
            pointwise_equivalence=equiv,
        ),
    )


def wills_capped(cfg, root, split):
    budget = cfg["max_iter"]
    pre = min(80, budget)
    legs = min(1201, (budget - pre) // 60)
    return relay(cfg, root, split, "wills_capped", [pre, legs, 60, 100], original=True)


def compare_wills_budget(cfg, root, settings):
    f = frozen(root)
    i = f["families"][f["primary"]]
    for split, stem in (("validation", "validation_models"), ("test", "test_models")):
        ours = row_views(root, stem)[i]
        reference = np.load(wills_capped(cfg, root, split), mmap_mode="r")
        measures, paired = readout(
            root, split, {f["primary"]: ours, "wills_capped": reference}, f["primary"]
        )
        measures.to_csv(root / ("wills_capped_" + split + ".csv"), index=False)
        paired.to_csv(root / ("wills_capped_" + split + "_paired.csv"), index=False)

    n = settings.get("full_primary_shots", 0)
    if n:
        if not 0 < n <= cfg["shots"]["test"]:
            raise ValueError("Invalid Wills primary prefix")
        outputs = {f["primary"]: row_views(root, "test_models")[i][:n]}
        for name in (f["ref"], "wills_capped", "tempo"):
            outputs[name] = np.load(root / (name + ".test.npy"), mmap_mode="r")[:n]
        outputs["wills_full"] = np.load(
            relay(cfg, root, "test", "wills_full", [80, 1201, 60, 100], n, True),
            mmap_mode="r",
        )
        small, pair = readout(root, "test", outputs, f["primary"])
        small.to_csv(root / "full_budget_matched_metrics.csv", index=False)
        pair.to_csv(root / "full_budget_matched_paired.csv", index=False)


def supplemental(cfg, root, spec):
    root = Path(root)
    for kind, det in spec.items():
        if kind == "wills_capped":
            compare_wills_budget(cfg, root, det)
            continue
        c = copy.deepcopy(cfg)
        c["circuit"] = kind
        c["shots"] = {"test": det["shots"]}
        c["seeds"]["test"] = det["test_seed"]
        suffix = root / "supplement" / kind
        with locked(suffix):
            prepare(c, suffix)
            if kind == "tempo_x":
                outputs = {
                    name: np.load(tempo(c, suffix, "test", name, cap), mmap_mode="r")
                    for name, cap in (
                        ("tempo10000", 10000),
                        (f"tempo{cfg['max_iter']}", cfg["max_iter"]),
                    )
                }
                m, d = readout(suffix, "test", outputs, "tempo10000")
            elif kind == "z_joint":
                from .bb_joint import refit

                f = frozen(root)
                models = model_list(root)
                assessed = dict(f["families"])
                if det.get("fit_shots"):
                    assessed["joint_refit"] = refit(cfg, root, det)
                ids = sorted(set(assessed.values()))
                native_family(c, suffix, "test", ids, "test_models", models)
                v = row_views(suffix, "test_models")
                outputs = {k: v[i] for k, i in assessed.items()}
                if det.get("feedback_ablation") and "joint_refit" in assessed:
                    no_features = replace(
                        models[assessed["joint_refit"]], name="joint_w0", weights=()
                    )
                    native_family(
                        c, suffix, "test", [0], "joint_feedback_ablation", [no_features]
                    )
                    outputs["joint_w0"] = row_views(suffix, "joint_feedback_ablation")[
                        0
                    ]
                outputs.update(reference_views(c, suffix, "test"))
                if "wills_capped" in spec:
                    outputs["wills_capped"] = np.load(
                        wills_capped(c, suffix, "test"), mmap_mode="r"
                    )
                q = det["full_baseline_shots"]
                if not 0 < q <= det["shots"]:
                    raise ValueError("Wills prefix must fit the joint test split")
                outputs["wills_full"] = np.load(
                    relay(
                        c, suffix, "test", "wills_full", [80, 1201, 60, 100], q, True
                    ),
                    mmap_mode="r",
                )
                pivot = "joint_refit" if "joint_refit" in assessed else f["primary"]
                m, d = readout(suffix, "test", outputs, pivot)
                # Compare the two budgets on the identical small Wills prefix as well.
                prefix = {k: v[:q] for k, v in outputs.items()}
                small, ds = readout(suffix, "test", prefix, pivot)
                small.to_csv(suffix / "full_budget_matched_metrics.csv", index=False)
                ds.to_csv(suffix / "full_budget_matched_paired.csv", index=False)
            else:
                raise ValueError("Unknown supplemental circuit")
            m.to_csv(suffix / "metrics.csv", index=False)
            d.to_csv(suffix / "paired.csv", index=False)


def run_stage(cfg, root, stage):
    snap = root / "experiment.json"
    from .bb_io import scientific_config

    if snap.exists() and read(snap) != scientific_config(cfg):
        raise ValueError("Stage/config mismatch")
    stages = (
        ("generate", "train", "validate", "test", "supplement", "report")
        if stage == "all"
        else (stage,)
    )
    for name in stages:
        t = time.perf_counter()
        if name == "generate":
            prepare(cfg, root)
        elif name == "train":
            fit(cfg, root)
        elif name == "validate":
            validate(cfg, root)
        elif name == "test":
            test(cfg, root)
        elif name == "supplement":
            supplemental(cfg, root, cfg.get("supplement", {}))
        elif name == "report":
            from .bb_plot import plot

            from .bb_report import render

            plot(root)
            render(root)
        timing = root / "timings.json"
        timings = read(timing) if timing.exists() else {}
        timings[name] = {
            "wall_seconds_including_resume": time.perf_counter() - t,
            "allocated_cpus": cpus(cfg),
        }
        dump(timing, timings)
        print("completed", name, round(time.perf_counter() - t, 2), "s", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True)
    p.add_argument(
        "--stage",
        choices=(
            "generate",
            "train",
            "validate",
            "test",
            "supplement",
            "report",
            "all",
        ),
        default="all",
    )
    a = p.parse_args()
    cfg = config(a.config)
    os.environ["RAYON_NUM_THREADS"] = str(cpus(cfg))
    with locked(a.out) as root:
        run_stage(cfg, root, a.stage)


if __name__ == "__main__":
    main()
