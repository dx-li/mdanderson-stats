"""Shared validation at numerical API boundaries."""

from math import isfinite as _isfinite

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


def finite(value: ArrayLike, name: str) -> FloatArray:
    if isinstance(value, np.ndarray) and value.dtype == np.float64:
        array = value
    else:
        array = np.asarray(value, dtype=np.float64)
    if array.size > 0 and not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def count(value: ArrayLike, name: str) -> FloatArray:
    if isinstance(value, np.ndarray) and value.dtype.kind in "iu":
        if value.size > 0 and np.any((value < 0) | (value >= 2**53)):
            raise ValueError(f"{name} must contain nonnegative integers smaller than 2**53")
        return value.astype(np.float64)
    array = finite(value, name)
    if array.size > 0 and np.any((array < 0) | (array != np.floor(array)) | (array >= 2**53)):
        raise ValueError(f"{name} must contain nonnegative integers smaller than 2**53")
    return array


def scalar(value: float, name: str) -> float:
    t = type(value)
    if t is float:
        if not _isfinite(value):
            raise ValueError(f"{name} must contain only finite values")
        return value
    if t is int:
        res = float(value)
        if not _isfinite(res):
            raise ValueError(f"{name} must contain only finite values")
        return res
    array = finite(value, name)
    if array.ndim != 0:
        raise ValueError(f"{name} must be a scalar")
    return float(array)
