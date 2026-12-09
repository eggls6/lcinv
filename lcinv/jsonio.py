"""Strict JSON output: NaN and infinities become null.

Python's `json` writes ``NaN`` and ``Infinity`` by default, which are not JSON: browsers,
`jq` and most other parsers reject the whole file. Every summary lcinv writes goes through
`dump`, which replaces non-finite floats by ``null`` and converts NumPy scalars and arrays.
"""
import json
import math

import numpy as np


def clean(obj):
    """Copy of `obj` with non-finite floats replaced by None and NumPy types converted."""
    if isinstance(obj, dict):
        return {str(k) if not isinstance(k, (str, int, float, bool)) and k is not None else k: clean(v)
                for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return clean(obj.tolist())
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def dump(obj, fh, **kw):
    """`json.dump` of ``clean(obj)`` with ``allow_nan=False``."""
    default = kw.pop("default", None)
    if default is not None:
        obj = json.loads(json.dumps(obj, default=default, allow_nan=True))   # apply `default` first
    json.dump(clean(obj), fh, allow_nan=False, **kw)
