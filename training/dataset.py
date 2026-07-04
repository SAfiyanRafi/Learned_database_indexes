import torch

from torch.utils.data import Dataset


class LearnedIndexDataset(Dataset):

    def __init__(
            self,
            keys,
            positions
    ):

        self.keys = keys
        self.positions = positions

    def __len__(self):

        return len(self.keys)

    def __getitem__(
            self,
            index
    ):

        key = torch.tensor(
            [self.keys[index]],
            dtype=torch.float32
        )

        position = torch.tensor(
            [self.positions[index]],
            dtype=torch.float32
        )

        return key, position