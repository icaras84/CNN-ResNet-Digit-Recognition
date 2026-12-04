import custom_dataset as ds

DATA_FILE = "./data/csv/train.csv"


def validate_dataset(data: ds.ImageDataset) -> None:
    expected_length = 42_000
    actual_length = len(data)
    assert actual_length == expected_length


def validate_split(data: ds.ImageDataset) -> None:
    train_ds, val_ds = ds.split_data(data, 30_000)
    assert len(train_ds) == 30_000
    assert len(val_ds) == 12_000


def main() -> None:
    dataset = ds.ImageDataset(DATA_FILE)
    validate_dataset(dataset)
    validate_split(dataset)


if __name__ == "__main__":
    main()
