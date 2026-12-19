"""Score frozen batch-policy choices against paired pilot records, including selection time."""

import pandas as pd


def replay(choices, scores):
    key = ["dataset", "shift", "seed"]
    if choices.duplicated(key).any() or scores.duplicated(key + ["method"]).any():
        raise ValueError("Duplicate conditions")
    usable = choices[choices.selected.notna()].copy()
    if not usable.selected.isin(["native", "pr12"]).all():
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


if __name__ == "__main__":
    import sys

    def read(path):
        frame = pd.read_json(path, lines=True)
        return frame.dropna(subset=["dataset", "shift", "seed"])

    replay(read(sys.argv[1]), read(sys.argv[2])).to_json(
        sys.argv[3], lines=True, orient="records", double_precision=15
    )
