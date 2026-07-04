import numpy as np


def load_dataset(file_path):

    with open(file_path, "rb") as file:

        dataset_size = np.fromfile(
            file,
            dtype=np.uint64,
            count=1
        )[0]

        keys = np.fromfile(
            file,
            dtype=np.uint32
        )

    positions = np.arange(
        len(keys),
        dtype=np.uint32
    )

    return dataset_size, keys, positions