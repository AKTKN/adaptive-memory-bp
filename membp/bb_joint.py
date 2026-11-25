"""Refit the local feedback policies on a separately sampled two-sector DEM."""

from copy import deepcopy
from .bb_io import prepare, read, dump, locked
from .bb_predict import native_family
from .bb_analysis import readout, row_views
from .native import Policy

FAMILIES = ("smooth4", "smooth9", "add4_additive", "add9_additive")


def refit(cfg, root, settings):
    """Screened candidate IDs use only the basis-sector training prefix."""
    sub = deepcopy(cfg)
    sub["circuit"] = "z_joint"
    sub["shots"] = {
        "train": settings["fit_shots"],
        "validation": settings["validation_shots"],
    }
    sub["seeds"].update(
        train=settings["fit_seed"], validation=settings["validation_seed"]
    )
    if (
        len({settings["fit_seed"], settings["validation_seed"], settings["test_seed"]})
        != 3
    ):
        raise ValueError("Joint calibration needs independent data splits")
    models = [Policy(**p) for p in read(root / "bank.json")]
    short = [i for i in read(root / "shortlist.json") if models[i].family in FAMILIES]
    with locked(root / "supplement" / "z_joint_fit") as out:
        prepare(sub, out)
        native_family(sub, out, "train", short, "train_models", models)
        train, _ = readout(out, "train", row_views(out, "train_models"))
        train["family"] = [models[i].family for i in train.model]
        train.to_csv(out / "training.csv", index=False)
        winners = (
            train.sort_values(["failed", "mean_iter", "model"])
            .groupby("family")
            .first()
        )
        ids = sorted(map(int, winners.model))
        native_family(sub, out, "validation", ids, "validation_models", models)
        val, _ = readout(out, "validation", row_views(out, "validation_models"))
        val.to_csv(out / "validation.csv", index=False)
        winner = int(val.sort_values(["failed", "mean_iter", "model"]).iloc[0].model)
        freeze = {
            "policy": winner,
            "family": models[winner].family,
            "candidate_ids": short,
            "validation_ids": ids,
            "fit_shots": sub["shots"]["train"],
            "validation_shots": sub["shots"]["validation"],
        }
        dump(out / "freeze.json", freeze)
        return winner
