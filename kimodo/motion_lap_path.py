"""An inter-key correction in the vertical direction only. Units here are scene millimetres."""
import numpy as np
from scipy.optimize import minimize


def minimal(bounds):
    """Smallest practical in-band change, smoothing both acceleration and jerk between fixed anchors."""
    n = len(bounds)
    eye = np.eye(n)
    speed = np.diff(eye, axis=0)
    accel = np.diff(speed, axis=0)
    jerk = np.diff(accel, axis=0)
    cost = eye+.4*speed.T@speed+100.*accel.T@accel+180.*jerk.T@jerk

    def value(x):
        gradient = cost @ x
        return .5*x@gradient, gradient

    low, high = bounds.T
    if not np.isfinite(bounds).all() or np.any(low > high):
        raise ValueError("No feasible vertical path.")
    if np.all((low <= 0.) & (high >= 0.)):
        return np.zeros(n)
    fit = minimize(value, np.clip(np.zeros(n), low, high), jac=True, method="L-BFGS-B", bounds=bounds,
                   options=dict(maxiter=280, ftol=1.e-12, gtol=1.e-6))
    if not np.isfinite(fit.x).all() or np.any(fit.x > high) or np.any(fit.x < low):
        raise ValueError("No bounded path.")
    return fit.x


def curve(scale, times, onset, locked, near, pad, ray):
    """Probe the hand and the third palm sample separately. Zero on every keyed sample, even if infeasible there."""
    upper = np.where(pad, ray[:, 1]+4.1, np.where(near, ray[:, 0]+4.1, np.inf))
    downward = ray[:, 0]+.62
    cap = 7.*scale
    bounds = np.stack([np.maximum(-cap, downward), np.minimum(cap, upper)], axis=1)
    bounds[np.isin(times, locked) | (times < onset)] = 0.
    return minimal(bounds)
