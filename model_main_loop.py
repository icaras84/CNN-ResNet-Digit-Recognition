"""
William Phomphakdee
CSE 163

This file defines a class that manages the logistics of model training
and evaluation, recording metrics, and saving model state dicts.
"""


import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.optim.lr_scheduler as sch

import custom_dataset as ds
import event_publisher as ep
import metric_utils as mu
import model_loop as ml
import unified_network as unif


def seed_everything(seed: int = 42) -> None:
    """
    Make everything deterministic.
    :param seed: seed number
    :return: None
    """
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


class ModelMainLoop:
    """
    A class to manage the logistics of model training and evaluation.
    """
    def __init__(self, model_dir: str, model_name: str,
                 epochs: int, num_classes: int,
                 stage_specs: list[unif.StageSpec],
                 train_loader: ds.DataLoaderType,
                 eval_loader: ds.DataLoaderType) -> None:
        self._model_dir: str = model_dir
        self._model_name: str = model_name
        self._epochs: int = epochs
        self._num_classes: int = num_classes
        self._stage_specs: list[unif.StageSpec] = stage_specs
        self._train_loader: ds.DataLoaderType = train_loader
        self._eval_loader: ds.DataLoaderType = eval_loader
        self._initialized_flag: bool = False

        os.makedirs(f'{self._model_dir}/metrics/', exist_ok=True)
        os.makedirs(f'{self._model_dir}/states/', exist_ok=True)

        # placeholders to initialize later
        self._model: unif.UnifiedNetwork

        self._optimizer: optim.Optimizer

        self._scheduler: optim.lr_scheduler.LRScheduler

        self._criterion: nn.Module
        self._criterion_name: str

        self._save_publisher: ep.EventPublisher[ml.SaveEvent]

        self._metrics_manager: mu.MetricLogger
        self._metrics_publisher: ep.EventPublisher[ml.EpochLogType]

        self._epoch_loop: ml.EpochLoop

        if torch.cuda.is_available():
            self._device_str = 'cuda'
        else:
            self._device_str = 'cpu'
        self._device = torch.device(self._device_str)

    def initialize(self) -> None:
        """
        Initialize the internal model, optimizer, scheduler, metrics publisher,
        save publisher, and epoch loop.
        :return:
        """
        self._model = unif.UnifiedNetwork(self._stage_specs,
                                          self._num_classes)
        self._model.to(self._device)

        self._criterion = nn.CrossEntropyLoss()
        self._criterion_name = "CrossEntropyLoss"
        self._optimizer = optim.SGD(self._model.parameters(), lr=0.05,
                                    momentum=0.9, weight_decay=1e-4)
        self._scheduler = sch.CosineAnnealingLR(self._optimizer,
                                                T_max=self._epochs,
                                                eta_min=1e-6)

        self._metrics_manager = mu.MetricLogger()
        self._metrics_publisher = ep.EventPublisher()
        self._metrics_publisher.subscribe(self._metrics_manager.add_metric)
        self._metrics_publisher.subscribe(self.notify_metric_added)

        self._save_publisher = ep.EventPublisher()
        self._save_publisher.subscribe(self.save_checkpoint)
        self._save_publisher.subscribe(self.notify_checkpoint_saved)

        self._epoch_loop = ml.EpochLoop(self._model, self._train_loader,
                                        self._eval_loader, self._optimizer,
                                        self._criterion, self._num_classes,
                                        self._device_str, self._scheduler,
                                        self._metrics_publisher,
                                        self._save_publisher)
        self._initialized_flag = True

    def save_checkpoint(self, event: ml.SaveEvent) -> None:
        """
        Create and save a checkpoint for the current epoch.
        :param event: epoch and model tuple
        :return: None
        """
        epoch, model = event
        crit_dict = ml.create_criterion_data(
            self._criterion_name, self._criterion
        )

        metadata = {
            'has_scheduler': True,
            'scheduler_state_dict': self._scheduler.state_dict()
        }
        checkpoint = ml.create_checkpoint_dict(model, self._optimizer,
                                               crit_dict, metadata)

        torch.save(checkpoint, f'{self._model_dir}/states/model_{epoch}.pt')

    def notify_checkpoint_saved(self, event: ml.SaveEvent) -> None:
        """
        Notify that the checkpoint was saved.
        :param event: SaveEvent
        :return: None
        """
        print(f'{self._model_name}: Model at epoch {event[0]} saved.')

    def notify_metric_added(self, event: ml.EpochLogType) -> None:
        """
        Print in the console that a metric has been added.
        :param event: EpochLogType
        :return: None
        """
        print(f'{self._model_name}: {event['epoch_type']} metric added.')

    def run(self) -> None:
        """
        Run the main loop of the model to both train and evaluate.
        :raise: RuntimeError if this object hasn't called .initialize()
        :return: None
        """
        if not self._initialized_flag:
            raise RuntimeError('Model is not initialized yet.')
        self._epoch_loop.loop(self._epochs)

        metrics_dir = (f'{self._model_dir}/metrics/'
                       f'{self._model_name}_metrics.parquet')
        self._metrics_manager.save_as_parquet(metrics_dir)
