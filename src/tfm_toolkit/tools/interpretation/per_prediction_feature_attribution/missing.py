# Copyright 2026 Nums AI Inc.
# SPDX-License-Identifier: Apache-2.0
# Adapted from Daniel Tobi's Causilo PR #34 for Toolkit's scalar prediction API.

"""Build feature coalitions by marking excluded query values as missing."""

import numpy as np


def masked_with_missing(query, mask):
    """Keep the original column labels and dtypes that can represent missing."""
    masked = query.copy()
    for position, column in enumerate(query.columns):
        if mask & (1 << position):
            continue
        values = query[column]
        dtype = values.dtype
        # NumPy integers and booleans cannot represent missing values. Nullable
        # pandas dtypes preserve even uint64 values in mixed-coalition batches.
        if isinstance(dtype, np.dtype):
            if dtype.kind in "iu":
                values = values.astype(f"{'UInt' if dtype.kind == 'u' else 'Int'}{dtype.itemsize * 8}")
            elif dtype.kind == "b":
                values = values.astype("boolean")
        masked[column] = values.mask([True])
    return masked
