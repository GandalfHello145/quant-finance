"""Two trading dates per reporting period attain both sharp support bounds."""

import numpy as np

from scripts.fee_geometry import _fee_limits, _real_array


def _lowest_knot(points, jumps, target):
    """Find a global minimum of the lower envelope by integrating its slope."""
    order = np.argsort(points, axis=1)
    knots = np.take_along_axis(points, order, axis=1)
    masses = np.take_along_axis(jumps, order, axis=1)
    # The middle jump of each period is negative. The first local minimum
    # need not be global. Only differences from the first value matter.
    slope = masses.cumsum(axis=1) - target
    change = slope[:, :-1] * np.diff(knots, axis=1)
    heights = np.hstack((np.zeros_like(target), change.cumsum(axis=1)))
    index = heights.argmin(axis=1, keepdims=True)
    return np.take_along_axis(knots, index, axis=1)


def _split_overlap(W, overlap, mu, remaining):
    """Allocate the central atoms in score order until the quantile is met."""
    order = np.argsort(mu, axis=1, kind="stable")
    mass = np.take_along_axis(W * overlap, order, axis=1)
    before = np.hstack((np.zeros_like(remaining), mass[:, :-1].cumsum(axis=1)))
    room = np.empty_like(W)
    np.put_along_axis(room, order, remaining - before, axis=1)
    # At a tie, at most one central atom needs to be split. Clipping also
    # covers quantiles at either extreme and deterministic or empty periods.
    left = np.divide(room, W, out=np.zeros_like(W), where=W > 0)
    return np.clip(left, 0.0, overlap)


def extremal_records(A, B, tv, down=1.0, up=1.0):
    """Construct ((a_low, b_low), (a_high, b_high)) for a single shared budget.

    A, B and tv are (paths, periods) arrays of totals and local TV distances.
    Use zero TV if either total vanishes. The outputs have two consecutive
    columns per period and can be passed directly to asymmetric_support.
    Both pairs preserve the summaries. They minimize and maximize support
    over nonnegative exposure records, with no trading strategy imposed.

    Linear interpolation between the pairs preserves all summaries too.
    Sorting costs O(k log k) for k periods per row.
    """
    down, up = _fee_limits(down, up)
    A, B, tv = (
        _real_array(a, name, 2, nonnegative=True) for a, name in [(A, "A"), (B, "B"), (tv, "tv")]
    )
    if A.shape != B.shape or A.shape != tv.shape or (tv > 1).any():
        raise ValueError("Expected matching block matrices with TV in [0,1]")
    if np.any(((A == 0) | (B == 0)) & (tv != 0)):
        raise ValueError("Set TV to zero on empty and one-sided blocks")

    # Work from the smaller tail to avoid rounding the target quantile to 1.
    swap = up > down
    if swap:
        A, B, down, up = B, A, up, down
    with np.errstate(over="raise"):
        W = A + B
        total = W.sum(axis=1, keepdims=True)
    target = total * ((up / down) / (1 + up / down))
    overlap = 1 - tv

    # These are (z+1)/2 or (z-1)/2, with a common shift per row. Measuring
    # from the heavier side preserves small differences near a unit score.
    high = B.sum(axis=1, keepdims=True) > A.sum(axis=1, keepdims=True)

    def score(a, b):
        return np.divide(np.where(high, -a, b), a + b, out=np.zeros_like(W), where=a + b > 0)

    mu = score(A, B)
    points = np.hstack((score(A, B * overlap), mu, score(A * overlap, B)))
    jumps = np.hstack((A + B * overlap, -W * overlap, B + A * overlap))
    pivot = _lowest_knot(points, jumps, target)
    # For the lower bound choose L if the pivot is at or above the local
    # mean and R otherwise. For the upper bound A*tv is already on the left.
    low = np.where(pivot >= mu, 0.0, overlap)
    upper = _split_overlap(W, overlap, mu, target - (A * tv).sum(axis=1, keepdims=True))

    def records(left):
        # A and B share the same split of the overlap. Put unmatched A
        # exclusively on the left date and unmatched B on the right.
        right = overlap - left
        a = np.stack((A * (tv + left), A * right), axis=2).reshape(len(A), -1)
        b = np.stack((B * left, B * (tv + right)), axis=2).reshape(len(B), -1)
        return (b, a) if swap else (a, b)

    return records(low), records(upper)
