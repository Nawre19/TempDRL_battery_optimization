import numpy as np


def asinh_standardize(values: np.ndarray, mean: np.ndarray | None = None,
                      scale: np.ndarray | None = None):
    """Transform heavy-tailed prices and optionally fit or apply standardization."""
    values = np.asarray(values, dtype=np.float32)
    transformed = np.arcsinh(values)
    if mean is None:
        mean = transformed.mean(axis=0)
    if scale is None:
        scale = transformed.std(axis=0)
        scale = np.where(scale < 1e-6, 1.0, scale)
    normalized = (transformed - mean) / scale
    return normalized, mean, scale
