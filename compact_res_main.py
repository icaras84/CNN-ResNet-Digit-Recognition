"""
William Phomphakdee
CSE 163

This file trains a small, compact ResNet, saves the metrics,
and saves the models per epoch to disk.
"""


from torch.utils.data import DataLoader

import custom_dataset as ds
import metric_utils as mu
import unified_network as unif
import model_main_loop as mml

MODEL_NAME = 'compact_res'


def model_loop() -> None:
    """
    Model training and evaluation loop.
    :return: None
    """
    dataset = ds.ImageDataset("./data/csv/train.csv")
    train_set, eval_set = ds.split_data(dataset, int(len(dataset) * 0.8))

    batch_size = 64
    train_loader = DataLoader(dataset=train_set, batch_size=batch_size,
                              shuffle=True)
    eval_loader = DataLoader(dataset=eval_set, batch_size=batch_size,
                             shuffle=False)

    model_spec: list[unif.StageSpec] = [
        (unif.ResidualNetworkBlock, 1, 1, 28, 2),
        (unif.ResidualNetworkBlock, 1, 28, 14, 2),
        (unif.ResidualNetworkBlock, 1, 14, 7, 2)
    ]

    main_loop = mml.ModelMainLoop(
        model_dir=f'./data/models/{MODEL_NAME}',
        model_name=MODEL_NAME,
        epochs=20, num_classes=10,
        stage_specs=model_spec,
        train_loader=train_loader,
        eval_loader=eval_loader
    )

    main_loop.initialize()
    main_loop.run()


def display_parquet() -> None:
    """
    Display a description of the metrics recorded.
    :return: None
    """
    parquet_file = (f'./data/models/{MODEL_NAME}/metrics/'
                    f'{MODEL_NAME}_metrics.parquet')
    df = mu.parquet_to_dataframe(parquet_file)
    print(df.describe())


def main() -> None:
    """
    Main function for compact model training.
    :return: None
    """

    # uncomment below comments to train model
    # mml.seed_everything()
    # model_loop()

    # uncomment below to see stats (the parquet file must exist)
    # display_parquet()
    print("Model training and evaluation finished.")


if __name__ == "__main__":
    main()
