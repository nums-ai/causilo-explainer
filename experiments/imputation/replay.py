"""Score frozen batch-policy choices against paired pilot records, including selection time."""

import pandas as pd


def replay(choices, scores, *, training_only=False):
    key = ["dataset", "shift", "seed"]
    if choices.duplicated(key).any() or scores.duplicated(key + ["method"]).any():
        raise ValueError("Duplicate conditions")
    usable = choices[choices.selected.notna()].copy()
    allowed = ["native", "pr12"]
    if training_only:
        allowed.extend(["multiple", "indicator", "median"])
    if not usable.selected.isin(allowed).all():
        raise ValueError("Unexpected choice")
    match = usable.merge(
        scores,
        left_on=key + ["selected"],
        right_on=key + ["method"],
        how="left",
        suffixes=("_choice", ""),
        validate="one_to_one",
    )
    for col in ["mask", "split"]:
        if (match[col].notna() & match[col].ne(match[col + "_choice"])).any():
            raise ValueError("Mismatched " + col)
    match["method"] = "policy"
    match["selection_seconds"] = match["seconds_choice"]
    match["seconds"] = match["seconds"] + match["selection_seconds"]
    return pd.concat([scores, match], ignore_index=True)


def training_replay(choices, pilot, supplement):
    """Keep the original seeded ensemble out of the conditional-draw comparison."""
    key = ["dataset", "shift", "seed"]
    scores = pd.concat([pilot[pilot.method != "multiple"], supplement], ignore_index=True)
    source = supplement[supplement.method == "multiple"][key + ["split", "mask", "train_hash"]].copy()
    source["train"] = source["shift"].str.split("-").str[0]
    source["fit_seed"] = source.seed.where(source.train != "original", 0)
    info = choices.rename(columns={"seed": "fit_seed", "split": "oof_split", "train_hash": "oof_hash"})
    matched = source.merge(
        info, on=["dataset", "train", "fit_seed"], how="inner", validate="many_to_one"
    )
    if not (matched.split.eq(matched.oof_split) & matched.train_hash.eq(matched.oof_hash)).all():
        raise ValueError("Training data mismatch")
    return replay(matched.drop(columns=["train_hash"]), scores, training_only=True)


if __name__ == "__main__":
    import sys

    def read(path):
        frame = pd.read_json(path, lines=True)
        return frame.dropna(subset=["dataset", "shift", "seed"])

    if len(sys.argv) == 5:
        choices = pd.read_json(sys.argv[1], lines=True).dropna(subset=["selected"])
        result = training_replay(choices, read(sys.argv[2]), read(sys.argv[4]))
    else:
        result = replay(read(sys.argv[1]), read(sys.argv[2]))
    result.to_json(sys.argv[3], lines=True, orient="records", double_precision=15)
