"""Shared fixed-context editing, dtype selection and scoring."""

from collections.abc import Hashable, Iterable, Iterator, Sequence
from decimal import Decimal
from math import isfinite
from numbers import Integral, Real

import numpy as np
import pandas as pd

from ._prediction import PredictionRun, PredictionTarget, numeric_scores


def _validate_values(values: Iterable[object]) -> None:
    for value in values:
        if not pd.api.types.is_scalar(value) or pd.isna(value):
            raise ValueError("Edits must be non-missing scalar values.")
        if isinstance(value, (complex, np.complexfloating)) or (
            isinstance(value, (Real, Decimal)) and not isfinite(value)
        ):
            raise ValueError("Numeric edits must be finite and real.")


def _rounds_integer(values: list[object], inferred: pd.Series | pd.Index) -> bool:
    """Mixed integer and floating-point inputs can lose low bits during inference."""
    return inferred.dtype.kind == "f" and any(
        isinstance(value, Integral) and int(value) != float(converted)
        for value, converted in zip(values, inferred)
    )


def _same_value(a: object, b: object, *, typed: bool = False) -> bool:
    """Compare in Python so NumPy cannot narrow the other operand."""
    if typed and type(a) is not type(b):
        return False  # Object columns can encode distinct tokens such as 1 and 1.0.
    if pd.isna(a) or pd.isna(b):
        return False  # Replacements are always non-missing.
    left = a.item() if isinstance(a, np.number) else a
    right = b.item() if isinstance(b, np.number) else b
    return bool(left == right)


def _edit_dtype(dtype, value):
    """Keep the column type when it represents this edit losslessly."""
    if isinstance(dtype, np.dtype) and dtype.kind in "iuf":
        if type(value) is dtype.type or (type(value) is float and dtype == np.dtype(float)):
            return dtype
        if (
            type(value) is int
            and dtype.kind in "iu"
            and np.iinfo(dtype).min <= value <= np.iinfo(dtype).max
        ):
            return dtype
    try:
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            candidate = pd.Series([value], dtype=dtype)
        if candidate.dtype == dtype and _same_value(candidate.iloc[0], value):
            return dtype
    except (TypeError, ValueError, OverflowError):
        pass
    if dtype.kind in "iuf" and isinstance(value, Real) and _same_value(float(value), value):
        return "Float64" if isinstance(dtype, pd.api.extensions.ExtensionDtype) else np.dtype(float)
    return np.dtype(object)


def _edit_groups(queries: pd.DataFrame, edits: list[dict[Hashable, object]]) -> dict:
    """Separate edits that would change the dtype of a neighboring scenario."""
    known = set(queries.columns)
    groups: dict = {}
    cache: dict = {}
    for j, changes in enumerate(edits):
        widened = {}
        for feature, value in changes.items():
            if feature not in known:
                raise ValueError(f"Unknown feature {feature!r}. Use a complete column label.")
            dtype = queries[feature].dtype
            if isinstance(dtype, pd.CategoricalDtype) and value not in dtype.categories:
                raise ValueError(f"Unknown category {value!r} for {feature!r}.")
            key = (feature, type(value), value)
            if key not in cache:
                cache[key] = _edit_dtype(dtype, value)
            if cache[key] != dtype:
                widened[feature] = cache[key]
        groups.setdefault(frozenset(widened.items()), []).append(j)
    return groups


def _changed(fields: dict, i: int, edit: dict) -> bool:
    return any(
        not _same_value(fields[k].iat[i], v, typed=pd.api.types.is_object_dtype(fields[k].dtype))
        for k, v in edit.items()
    )


def _settings(
    points: list[int], edits: list[dict[Hashable, object]], n_rows: int
) -> Iterator[tuple[int, list[int]]]:
    """Avoid a lookup table when there are more queries than settings."""
    if len(points) <= n_rows:
        for j in points:
            yield j, [j]
        return
    # Different names can share a prediction. Only merge identical typed
    # replacements, never approximate numbers or different object tokens.
    aliases: dict = {}
    for j in points:
        key = frozenset((k, type(v), v, repr(v)) for k, v in edits[j].items())
        aliases.setdefault(key, []).append(j)
    for group in aliases.values():
        yield group[0], group


def _edited_rows(source: pd.DataFrame, edit: dict, widened: dict) -> pd.DataFrame:
    """Make an independent table with the lossless types chosen by _edit_groups."""
    rows = source.copy()
    for feature, value in edit.items():
        dtype = widened.get(feature, source[feature].dtype)
        if isinstance(dtype, np.dtype) and dtype.kind in "iuf":
            rows[feature] = np.full(len(rows), value, dtype=dtype)
        elif isinstance(dtype, pd.CategoricalDtype):
            code = dtype.categories.get_loc(value)
            rows[feature] = pd.Categorical.from_codes(np.full(len(rows), code), dtype=dtype)
        else:
            rows[feature] = pd.Series([value] * len(rows), index=rows.index, dtype=dtype)
    return rows


def _changed_rows(rows: pd.DataFrame, edit: dict, widened: dict) -> np.ndarray:
    """Compare in the original dtype only after lossless conversion was verified."""
    mask = np.zeros(len(rows), dtype=bool)
    for feature, value in edit.items():
        field = rows[feature]
        dtype = field.dtype
        if feature not in widened and isinstance(dtype, np.dtype) and dtype.kind in "iuf":
            mask |= field.to_numpy(copy=False) != np.asarray(value, dtype=dtype)
        elif feature not in widened and isinstance(dtype, pd.CategoricalDtype):
            mask |= field.array.codes != dtype.categories.get_loc(value)
        else:
            typed = pd.api.types.is_object_dtype(dtype)
            mask |= np.fromiter(
                (not _same_value(v, value, typed=typed) for v in field.array), bool, count=len(rows)
            )
    return mask


def _class_scores(frame: pd.DataFrame, labels: Sequence, index: pd.Index) -> np.ndarray:
    """Read a full probability matrix once when its columns already match."""
    if len(labels) == len(frame.columns) and list(frame.columns) == list(labels):
        if not frame.index.equals(index) or any(dtype.kind not in "iuf" for dtype in frame.dtypes):
            raise ValueError("Expected numeric probabilities aligned with the queries.")
        values = frame.to_numpy(dtype=float, copy=False, na_value=np.nan)
        if not np.isfinite(values).all():
            raise ValueError("Expected finite class probabilities.")
        return values
    return np.column_stack([numeric_scores(frame[k], index) for k in labels])


def _automatic(
    run: PredictionRun,
    labels: Sequence[Hashable | None],
    columns: pd.Index,
    edits: list[dict[Hashable, object]],
) -> Iterator[tuple[Hashable | None, pd.Series, pd.DataFrame]]:
    """Keep the original query shape and order for every distinct input setting."""
    queries = run.queries
    groups = _edit_groups(queries, edits)
    original = np.column_stack([numeric_scores(run.scores(k), queries.index) for k in labels])
    scores = np.repeat(original[:, None, :], len(edits), axis=1)

    for signature, points in groups.items():
        dtypes = dict(signature)
        for j, destinations in _settings(points, edits, len(queries)):
            edit = edits[j]
            changed = _changed_rows(queries, edit, dtypes)
            if not changed.any():
                continue
            values = _score_batch(run, labels, edit, dtypes)
            scores[np.flatnonzero(changed)[:, None], destinations, :] = values[changed, None, :]

    for k, label in enumerate(labels):
        yield (
            label,
            pd.Series(original[:, k], index=queries.index, name="original", copy=True),
            pd.DataFrame(scores[:, :, k], index=queries.index, columns=columns),
        )


def _replay(run, class_label, columns, edits):
    _, baseline, frame = next(_automatic(run, [class_label], columns, edits))
    return baseline, frame


def _cache_value(dtype, value):
    # A numeric grid may contain NumPy scalars while manual edits use Python
    # numbers. Compare the actual representation passed to the predictor.
    if isinstance(dtype, np.dtype) and dtype.kind in "iuf":
        return dtype, np.asarray(value, dtype=dtype).tobytes()
    return type(value), value, repr(value)


def _edit_key(fields, edit, widened):
    return frozenset((k, _cache_value(widened.get(k, fields[k].dtype), v)) for k, v in edit.items())


def _score_batch(run: PredictionRun, labels, edit, widened, key=None, *, target=None) -> np.ndarray:
    """Share full-batch replays with focused views, keeping at most 10,000 scores."""
    cache = run.batch_scores if len(labels) == 1 else None
    if cache is not None:
        cache_key = (tuple(labels), key or _edit_key(run.queries, edit, widened))
        if cache_key in cache:
            run.usage.cache_hits += 1
            return cache[cache_key]
    rows = _edited_rows(run.queries, edit, widened)
    if target is not None:
        values = target.scores(rows)[:, None]
    else:
        output = run.predict(rows)
        if isinstance(output, pd.DataFrame):
            values = _class_scores(output, labels, rows.index)
        else:
            values = numeric_scores(output, rows.index)[:, None]
    if cache is not None and values.size <= 10_000:
        # Public batch views always select a single output, so each entry has
        # the same size. Avoid retaining the model's original probability matrix.
        if len(cache) >= 10_000 // values.size:
            cache.pop(next(iter(cache)))
        cache[cache_key] = values.copy()
    return values


def score_edits(target: PredictionTarget, edits: list[dict], cache: dict | None = None) -> np.ndarray:
    """Replay one selected query at its original batch position and precision.

    Keep the original query shape and order during replay.
    A cache belongs to one analysis session, query and output class.
    """
    queries = target.run.queries
    groups = _edit_groups(queries, edits)
    fields = {k: queries[k] for edit in edits for k in edit}
    scores = np.full(len(edits), target.prediction, dtype=float)
    if cache is None:
        cache = {}
    for signature, points in groups.items():
        widened = dict(signature)
        for j in points:
            edit = edits[j]
            if not _changed(fields, target.position, edit):
                continue
            key = _edit_key(fields, edit, widened)
            if key not in cache:
                scores_for_batch = _score_batch(
                    target.run, [target.class_label], edit, widened, key, target=target
                )
                cache[key] = scores_for_batch[target.position, 0]
            else:
                target.run.usage.cache_hits += 1
            scores[j] = cache[key]
    return scores
