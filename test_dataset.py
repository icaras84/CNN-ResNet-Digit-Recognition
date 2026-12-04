import dataset as ds

DATA_FILE = "./data/csv/train.csv"


def validate_dataset(data: ds.ImageDataset) -> None:
    expected_length = 42_000
    actual_length = len(data)
    assert actual_length == expected_length


def validate_split(data: ds.ImageDataset) -> None:
    pass  # placeholder


def main() -> None:
    dataset = ds.ImageDataset(DATA_FILE)
    validate_dataset(dataset)
    validate_split(dataset)


if __name__ == "__main__":
    main()
