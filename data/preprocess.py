import numpy as np


def normalize_keys(keys):

    key_min = float(keys.min())
    key_max = float(keys.max())

    normalized = (
        keys.astype(np.float64) - key_min
    ) / (
        key_max - key_min
    )

    return normalized.astype(np.float32), key_min, key_max


def normalize_positions(positions):

    position_max = float(
        positions.max()
    )

    normalized = (
        positions.astype(np.float64)
    ) / position_max

    return normalized.astype(np.float32), position_max


def denormalize_position(
        normalized_position,
        position_max
):

    return normalized_position * position_max