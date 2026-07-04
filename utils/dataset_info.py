import numpy as np


def print_dataset_info(
    dataset_name,
    dataset_size,
    keys,
    positions
):

    print("\n" + "=" * 60)
    print("               DATASET INFORMATION")
    print("=" * 60)

    print(f"Dataset Name         : {dataset_name}")
    print(f"Dataset Size         : {dataset_size:,}")
    print(f"Number of Keys       : {len(keys):,}")

    print("\nKey Information")
    print("-" * 60)

    print(f"Minimum Key          : {keys.min()}")
    print(f"Maximum Key          : {keys.max()}")
    print(f"Key Data Type        : {keys.dtype}")

    print("\nPosition Information")
    print("-" * 60)

    print(f"Minimum Position     : {positions.min()}")
    print(f"Maximum Position     : {positions.max()}")
    print(f"Position Data Type   : {positions.dtype}")

    print("=" * 60)