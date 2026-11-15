"""Remove global translation and isotropic dilation in activation space."""

import numpy as np


def remove_global_motion(x: np.ndarray, velocity: np.ndarray) -> tuple[np.ndarray, dict]:
    """Fit v_i = translation + dilation * (x_i - mean(x)) by least squares.

    The fit uses all activation coordinates and equal probe weights. It removes
    no rotation, shear, or coordinate-specific scaling. Dilation is unconstrained;
    the corresponding checkpoint scale is 1 + dilation.
    """
    x = np.asarray(x, dtype=np.float64)
    velocity = np.asarray(velocity, dtype=np.float64)
    if x.ndim != 2 or x.shape != velocity.shape or min(x.shape) == 0:
        raise ValueError("Source and velocity must be nonempty matrices of the same shape")
    if not np.isfinite(x).all() or not np.isfinite(velocity).all():
        raise ValueError("Source and velocity must be finite")
    centered = x - x.mean(axis=0)
    translation = velocity.mean(axis=0)
    translated = velocity - translation
    source_energy = float(np.sum(centered**2))
    dilation = float(np.sum(centered * translated) / source_energy) if source_energy else 0.0
    residual = translated - dilation * centered
    energy = float(np.sum(velocity**2))
    residual_energy = float(np.sum(residual**2))
    return residual, {
        "translation": translation.tolist(),
        "dilation": dilation,
        "checkpoint_scale": 1.0 + dilation,
        "scale_identifiable": source_energy > 0.0,
        "displacement_energy": energy,
        "translation_energy": float(len(x) * np.sum(translation**2)),
        "dilation_energy": dilation**2 * source_energy,
        "residual_energy": residual_energy,
        "removed_energy_fraction": 1.0 - residual_energy / energy if energy else None,
    }
