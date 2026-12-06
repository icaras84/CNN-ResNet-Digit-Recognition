"""
William Phomphakdee
CSE 163

This file validates if PyTorch can understand ImageDataset
as a source to pull input data from.
"""


import custom_dataset as ds
import os


DATA_FILE = "./data/csv/train.csv"


def validate_dataset(data: ds.ImageDataset) -> None:
    """
    This function validates that the ImageDataset can read all
    the data within the train.csv
    :param data: ImageDataset object
    :return: None
    """
    expected_length = 42_000
    actual_length = len(data)
    assert actual_length == expected_length


def validate_split(data: ds.ImageDataset) -> None:
    """
    This function validates that the dataset can be split and those
    subsets are at the expected length.
    :param data: ImageDataset object
    :return: None
    """
    train_ds, val_ds = ds.split_data(data, 30_000)
    assert len(train_ds) == 30_000
    assert len(val_ds) == 12_000


def main() -> None:
    """
    This function runs the dataset testing functions.
    :return: None
    """
    dataset = ds.ImageDataset(DATA_FILE)
    validate_dataset(dataset)
    validate_split(dataset)
    print(f"{os.path.basename(__file__)}: All tests passed.")


if __name__ == "__main__":
    main()
