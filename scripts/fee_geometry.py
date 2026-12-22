"""Pathwise comparisons under redistribution of proportional fees across dates.

Every row is one matched pair of paths. Both hedges face the SAME fee shock
within a row. The optimizer may vary between rows, so this is a stress test
with hindsight, not a predictable trading rule or one calendar for all paths.
"""

import numpy as np


def _real_array(x, name, ndim, *, nonnegative=False):
    a = np.asarray(x)
    if a.ndim != ndim or not a.size or a.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be a nonempty {ndim}D array of real numbers")
    a = np.asarray(a, dtype=float)
    if not np.isfinite(a).all() or (nonnegative and (a < 0).any()):
        raise ValueError(f"{name} contains a nonfinite or inadmissible entry")
    return a


def group_dates(a, labels):
    """Sum each row over consecutive dates with the same integer label.

    Labels must be nondecreasing. Gaps between labels do not add empty blocks.
    Each block then receives one common shock, constant on all its dates.
    """
    a = _real_array(a, "a", 2, nonnegative=True)
    labels = np.asarray(labels)
    if (
        labels.shape != (a.shape[1],)
        or labels.dtype.kind not in "iu"
        or (labels[1:] < labels[:-1]).any()
    ):
        raise ValueError("Expected one nondecreasing integer label per exposure date")
    starts = np.r_[0, 1 + np.flatnonzero(labels[1:] != labels[:-1])]
    with np.errstate(over="raise"):
        return np.add.reduceat(a, starts, axis=1)


def _fee_limits(down, up):
    down = float(_real_array(down, "down", 0))
    up = float(_real_array(up, "up", 0))
    if down <= 0 or up <= 0:
        raise ValueError("Both fee limits must be strictly positive")
    return down, up


def _quantile_residual(a, b, down, up):
    """Weights, centered scores and scale factors for the dual objective."""
    a = _real_array(a, "a", 2, nonnegative=True)
    b = _real_array(b, "b", 2, nonnegative=True)
    if a.shape != b.shape:
        raise ValueError("Expected matching exposure matrices")
    with np.errstate(over="raise"):
        w = a + b
        half = 0.5 * w.sum(axis=1, keepdims=True)
    d = b - a

    # Near either endpoint, d/w can round to +1 or -1 on every date.
    # Shift the origin in those rows: -a/w = (d/w-1)/2, b/w = (d/w+1)/2.
    # Both preserve the quantile ordering and halve absolute distances.
    def mass(mask):
        return np.sum(w, axis=1, where=mask, keepdims=True)

    high, low = d > 0.5 * w, d < -0.5 * w
    if down == up:
        upper, lower = mass(high) >= half, mass(low) >= half
    else:
        # Locate the up/(down+up) quantile by comparing mass on each side.
        left, right = down / max(down, up), up / max(down, up)
        upper = right * mass(high) >= left * mass(~high)
        lower = left * mass(low) >= right * mass(~low)
    score = np.where(upper, -a, np.where(lower, b, d))
    np.divide(score, w, out=score, where=w > 0)
    order = np.argsort(score, axis=1)
    weights = np.take_along_axis(w, order, axis=1)
    cumulative = weights.cumsum(axis=1)
    if down == up:
        rank = np.argmax(cumulative >= cumulative[:, -1:] - cumulative, axis=1)
    else:
        # Sum the right tail directly when it may be tiny relative to the total.
        tail = np.zeros_like(weights)
        tail[:, :-1] = weights[:, :0:-1].cumsum(axis=1)[:, ::-1]
        rank = np.argmax(left * cumulative >= right * tail, axis=1)
    rows = np.arange(len(a))
    pivot = score[rows, order[rows, rank]][:, None]
    return w, score - pivot, np.where((upper | lower).ravel(), 2.0, 1.0)


def exposure_support(a, b, *, witness=False):
    """Maximize (b-a) @ u subject to (a+b) @ u = 0 and |u_j| <= 1, row by row.

    Inputs are nonnegative terminal fee exposures with shape (paths, dates).
    The default result is the vector Gamma. With witness=True return (Gamma, u)
    with one maximizing row of u per path. Zero-weight dates get zero shocks.

    For w=a+b, d=b-a the dual minimum sum |d-lambda*w| is attained at a
    weighted median of d/w. Sorting is O(m log m) for m dates per row.
    """
    w, residual, scale = _quantile_residual(a, b, 1.0, 1.0)
    gamma = np.sum(w * np.abs(residual), axis=1)
    gamma *= scale
    if not witness:
        return gamma

    # Saturate off the median. On the median, split the balancing shock
    # equally across ties. The weighted median guarantees |fraction| <= 1.
    u = np.sign(residual)
    tied = residual == 0
    mass = np.sum(w, axis=1, where=tied)
    fraction = np.zeros_like(mass)
    np.divide(-np.sum(w * u, axis=1), mass, out=fraction, where=mass > 0)
    np.copyto(u, np.clip(fraction, -1.0, 1.0)[:, None], where=tied)
    u[w == 0] = 0.0
    return gamma, u


def gap_envelope(error_a, error_b, gamma):
    """Return nominal gap, penalty per unit shock, and strict-win radius for A.

    Nominal errors A and B become A-h*a@u and B-h*b@u, respectively.
    Since (a+b)@u=0, their sum is invariant. Thus the least possible
    squared-error difference B(h)^2 - A(h)^2 is gap - h*penalty.
    For h >= 0 this is strictly positive exactly when h < radius.
    If actual fees must stay nonnegative, restrict h to the admissible range.
    """
    a = _real_array(error_a, "error_a", 1)
    b = _real_array(error_b, "error_b", 1)
    gamma = _real_array(gamma, "gamma", 1, nonnegative=True)
    if not a.shape == b.shape == gamma.shape:
        raise ValueError("Expected equally sized vectors of errors and support values")
    with np.errstate(over="raise"):
        total, difference = b + a, b - a
        gap = total * difference
        penalty = np.abs(total) * gamma
    # Cancel |B+A| analytically on strict wins, before dividing.
    win = np.abs(a) < np.abs(b)
    radius = np.where(win, np.inf, 0.0)
    np.divide(np.abs(difference), gamma, out=radius, where=win & (gamma > 0))
    return gap, penalty, radius


def asymmetric_support(a, b, down, up):
    """Maximize (b-a) @ u with (a+b) @ u = 0 and -down <= u_j <= up.

    Both limits are strictly positive scalars. The returned vector has one
    support value per path. The dual charges 'down' on negative residuals
    and 'up' on positive ones, giving the up/(down+up) weighted quantile.
    To stress the opposite direction, exchange a and b or exchange the limits.
    """
    down, up = _fee_limits(down, up)
    w, residual, scale = _quantile_residual(a, b, down, up)
    weighted = w * residual
    losses = np.where(weighted < 0, -down * weighted, up * weighted)
    return scale * np.sum(losses, axis=1)


def tv_bounds(A, B, tv, down=1.0, up=1.0):
    """Sharp lower and upper support at fixed positive totals and TV distance.

    Here A=sum(a), B=sum(b), and tv=sum(abs(a/A-b/B))/2 along each row.
    The inputs A, B and tv may be scalars or broadcast-compatible arrays.
    The lower endpoint can be attained on two dates and the upper on three.
    """
    down, up = _fee_limits(down, up)
    A, B, tv = np.broadcast_arrays(
        _real_array(A, "A", np.ndim(A)),
        _real_array(B, "B", np.ndim(B)),
        _real_array(tv, "tv", np.ndim(tv)),
    )
    if (A <= 0).any() or (B <= 0).any() or ((tv < 0) | (tv > 1)).any():
        raise ValueError("Expected positive totals and total variation in [0, 1]")

    # Divide through by max(A,B) to avoid forming A*B. Write W-A*tv as
    # B+A*(1-tv), keeping the small mass when tv=1 and A is much larger.
    norm = np.maximum(A, B)
    x, y = A / norm, B / norm
    common = np.minimum(A, B) * tv
    # A relative mass can underflow to zero only for extreme scale ratios.
    # In that case the infinite candidate cannot minimize at tv=1.
    with np.errstate(divide="ignore", over="ignore"):
        lower = 2 * np.minimum(common * down / (y + x * (1 - tv)), common * up / (x + y * (1 - tv)))
        overlap_bound = common * down / (x + y) + common * up / (x + y)
        upper = 2 * np.minimum(overlap_bound, np.minimum(A * down, B * up))
    return lower, upper
