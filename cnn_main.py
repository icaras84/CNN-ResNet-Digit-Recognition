"""
William Phomphakdee
CSE 163

This file is the script to train and evaluate UnifiedNetwork with
Convolution blocks (traditional CNN).
"""


import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.optim.lr_scheduler as sch
import torch.utils.data as data

import custom_dataset as ds
import event_publisher as ep
import metric_utils as mu
import model_loop as ml
import unified_network as unif

# 1. Enforce deterministic CUDA behavior before initializing tensors
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
DATA_FILE = "./data/csv/train.csv"
MODEL_TYPE = "cnn_unified_network"
MODELS_DIR = "./data/models/" + MODEL_TYPE
METRICS_FILE = MODELS_DIR + "/metrics.parquet"


def seed_everything(seed: int = 42) -> None:
    """
    Make everything deterministic.
    :param seed: seed number
    :return: None
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


class Saver:
    """
    A class that saves stuff about the model and what it is trained with.
    """
    def __init__(self, optimizer: optim.Optimizer, criterion: nn.Module,
                 criterion_name: str, scheduler: sch.LRScheduler,
                 filepath_base: str) -> None:

        # these MUST be references, not copies
        self._optimizer_ref = optimizer
        self._criterion_ref = criterion
        self._scheduler_ref = scheduler

        self._criterion_name = criterion_name
        self._file_path = f'./data/models/{filepath_base}/'

        if not os.path.exists(self._file_path):
            os.makedirs(self._file_path)

    def save_checkpoint(self, event: tuple[int, unif.UnifiedNetwork])\
            -> None:
        """
        Create and save a checkpoint for the current epoch.
        :param event: epoch and model tuple
        :return: None
        """
        epoch, model = event
        crit_dict = ml.create_criterion_data(
            self._criterion_name, self._criterion_ref
        )

        metadata = {
            'has_scheduler': True,
            'scheduler_state_dict': self._scheduler_ref.state_dict()
        }
        checkpoint = ml.create_checkpoint_dict(model, self._optimizer_ref,
                                               crit_dict, metadata)

        print(f"Epoch {epoch} finished. Saving...")
        torch.save(checkpoint, f'{self._file_path}/model_{epoch}.pt')

    def get_filepath(self) -> str:
        """
        Function to return the filepath of the checkpoint folder.
        :return:
        """
        return self._file_path


def create_model(device: torch.Device) -> unif.UnifiedNetwork:
    """
    Create a UnifiedNetwork with Convolution blocks.
    :param device: target device
    :return: UnifiedNetwork
    """
    stage_spec: list[unif.StageSpec] = [
        (unif.ConvolveNetworkBlock, 20, 1, 32, 2),
        (unif.ConvolveNetworkBlock, 20, 32, 64, 2),
        (unif.ConvolveNetworkBlock, 10, 64, 128, 2)
    ]

    model = unif.UnifiedNetwork(stage_spec, 10)
    model.to(device)
    return model


def model_loop() -> None:
    """
    Function to train and evaluate UnifiedNetwork with Convolution blocks.
    Also saves model weights and metrics associated to each epoch.
    :return:
    """

    main_dataset = ds.ImageDataset(DATA_FILE)
    train_subset, eval_subset = ds.split_data(main_dataset,
                                              int(len(main_dataset) * 0.8))

    batch_size = 64
    train_loader = data.DataLoader(train_subset, batch_size=batch_size,
                                   shuffle=True)
    eval_loader = data.DataLoader(eval_subset, batch_size=batch_size,
                                  shuffle=False)

    epoch_lim = 20
    device_str = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(device_str)

    model = create_model(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.SGD(model.parameters(), lr=0.05,
                          momentum=0.9, weight_decay=1e-4)

    scheduler = sch.CosineAnnealingLR(optimizer, T_max=epoch_lim,
                                      eta_min=1e-6)

    save_event_publisher = ep.EventPublisher()
    log_event_publisher = ep.EventPublisher()

    save_subscriber = Saver(optimizer, criterion, "CrossEntropyLoss",
                            scheduler, MODEL_TYPE)
    save_event_publisher.subscribe(save_subscriber.save_checkpoint)

    log_subscriber = mu.MetricLogger()
    log_event_publisher.subscribe(log_subscriber.add_metric)

    epoch_loop = ml.EpochLoop(model, train_loader, eval_loader, optimizer,
                              criterion, 10, device_str, scheduler,
                              log_event_publisher, save_event_publisher)
    epoch_loop.loop(epoch_lim)
    log_subscriber.save_as_parquet(METRICS_FILE)


def display_parquet() -> None:
    """
    Display a description of the metrics recorded.
    :return: None
    """
    df = mu.parquet_to_dataframe(METRICS_FILE)
    print(df.describe())


def main() -> None:
    """
    Main function to train and evaluate UnifiedNetwork with
    Convolution blocks.
    :return: None
    """
    """
    seed_everything()
    model_loop()  # uncomment to train
    """

    display_parquet()
    print("Model training and evaluation finished.")


if __name__ == "__main__":
    main()
