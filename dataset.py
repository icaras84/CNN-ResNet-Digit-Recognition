"""
William Phomphakdee
CSE 163

This file contains a Dataset class that provides Pytorch Dataset interface
for the UnifiedNetwork to work with and a method to split the dataset.
"""

from typing import Callable, Optional

import numpy as np
import torch as pyt
import torch.nn.functional as pytf
from torch import Tensor
from torch.utils.data import Dataset, random_split, Subset

# declare type for a PyTorch transform
Transform = Optional[Callable[[Tensor], Tensor]]


class ImageDataset(Dataset):
    """
    A class that allows PyTorch to read parsed data from a csv file.
    In this case, hardcoded to be formatted as MNIST data and one-hot
    encoded labels for classification.
    """
    def __init__(self, csv_file : str) -> None:
        arr = np.genfromtxt(csv_file,  # CSV to MNIST csv
                            delimiter=',',  # CSV is comma-spaced
                            skip_header=1)  # column names, so skip header

        # format is the label, then pixel data
        self._labels: Tensor = pyt.from_numpy(arr[:, 0].astype('int64'))
        self._images: Tensor = pyt.from_numpy(arr[:, 1:]).float()
        self._images = self._images.div(255.0).view(-1, 1, 28, 28)

        self._one_hot_labels: Tensor = pytf.one_hot(self._labels, 10)

    def __len__(self) -> int:
        """
        Returns the length of the dataset.
        :return: length of the dataset
        """
        return len(self._labels)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        """
        Given the index, returns a tuple of image and the one-hot encoded label
        :param index: image index
        :return: (image, label)
        """
        output = self._images[index]
        return output, self._one_hot_labels[index]


class WrappedSubset(Dataset):
    """
    A class that wraps around a subset of the dataset with a transformation.
    """
    def __init__(self, dataset: Subset, transform: Transform = None) -> None:
        self._dataset = dataset
        self._transform = transform

    def __len__(self) -> int:
        return len(self._dataset)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        img, label = self._dataset[index]
        if self._transform:
            img = self._transform(img)
        return img, label


def split_data(to_split: ImageDataset, reserve_train: int)\
        -> tuple[Subset, Subset]:
    """
    Given a Dataset object and a number of images to reserve for training,
    return a subset for training and a subset for testing.
    :param to_split: full dataset to split
    :param reserve_train: how many images to reserve for training
    :return: (training subset, testing subset)
    """
    # find the full length of the dataset
    full_len = len(to_split)

    # first number is how many to reserve for training
    # second number is how many to reserve for evaluation (i.e. the rest)
    split_values = [reserve_train, full_len - reserve_train]

    # return as unrolled tuple (random split technically returns a list)
    train_set, test_set = random_split(to_split, split_values)
    # assemble a proper tuple
    return train_set, test_set
