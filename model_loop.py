"""
William Phomphakdee
CSE 163

This file contains the class needed to run a training loop and
evaluation loop.
"""


from typing import TypedDict, Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch import Tensor
from torch.utils.data import DataLoader

from event_publisher import EventPublisher
from unified_network import UnifiedNetwork
import unified_network as unif

# custom type for readability
RunDevice = torch.device

BatchType = tuple[Tensor, Tensor]

OptimizerType = optim.Optimizer

StatType = tuple[float, float, Tensor]

EpochLogType = TypedDict('EpochLogType', {
    "epoch_num": int,
    "epoch_type": str,
    "epoch_stats": StatType
})

SaveEvent = tuple[int, unif.UnifiedNetwork]

SchedulerType = torch.optim.lr_scheduler.LRScheduler


class ConfusionMatrix:
    """
    A class that represents a confusion matrix for model evaluation.
    """
    def __init__(self, num_classes: int, device: RunDevice) -> None:
        self._num_classes = num_classes
        self._device = device

        cm_dim = (self._num_classes, self._num_classes)
        self._confusion_matrix = torch.zeros(cm_dim,
                                             dtype=torch.int64,
                                             device=device)

    @torch.no_grad()
    def update(self, predictions: Tensor, labels: Tensor) -> None:
        """
        Updates the confusion matrix with the predictions and labels made
        by the model (ideally in one epoch).
        :param predictions: model predictions
        :param labels: expected prediction labels
        :return: None
        """
        pred = predictions.to(self._device)
        lbls = labels.to(self._device)
        idx = lbls * self._num_classes + pred

        total_elements = self._num_classes * self._num_classes
        counts = torch.bincount(idx, minlength=total_elements)

        self._confusion_matrix += counts.view(self._num_classes,
                                              self._num_classes)

    def get_raw_confusion_matrix(self) -> Tensor:
        """
        Fetches the raw confusion matrix.
        :return: internal confusion matrix
        """
        return self._confusion_matrix

    def reset(self) -> None:
        """
        Resets the confusion matrix elements to zero.
        :return: None
        """
        self._confusion_matrix.zero_()

    def get_accuracy(self) -> float:
        """
        Returns the accuracy of the model via confusion matrix
        computation.
        :return: associated model accuracy
        """
        diagonal = self._confusion_matrix.diagonal()
        elem_sum = self._confusion_matrix.sum()
        return (diagonal.sum() / elem_sum.clamp(min=1)).item()

    def get_recall_norm(self) -> Tensor:
        """
        Returns the recall of the model via confusion matrix.
        :return: confusion matrix normalized for recall analysis
        """
        cm = self._confusion_matrix.to(torch.float64)
        denom = self._confusion_matrix.sum(dim=1, keepdim=True)
        return cm / denom.clamp(min=1)

    def get_precision_norm(self) -> Tensor:
        """
        Returns the precision of the model via confusion matrix.
        :return: confusion matrix normalized for model precision analysis
        """
        cm = self._confusion_matrix.to(torch.float64)
        denom = self._confusion_matrix.sum(dim=0)
        return cm / denom.clamp(min=1)

    def get_overall_norm(self) -> Tensor:
        """
        Returns the overall confusion matrix normalized.
        The diagonal is not useful since this method mixes both
        recall and precision.
        :return: mathematically normalized confusion matrix
        """
        cm = self._confusion_matrix.to(torch.float64)
        denom = self._confusion_matrix.sum()
        return cm / denom.clamp(min=1)


class EpochLoop:
    """
    This class establishes and controls all the variables needed
    to train and evaluate a model along with logging and saving.
    """
    def __init__(self, model: UnifiedNetwork,
                 train_loader: DataLoader,
                 eval_loader: DataLoader,
                 optimizer: OptimizerType,
                 criterion: nn.Module,
                 num_classes: int,
                 device: str = 'cpu',
                 scheduler: Optional[SchedulerType] = None,
                 logger: Optional[EventPublisher[EpochLogType]] = None,
                 saver: Optional[EventPublisher[tuple[int, UnifiedNetwork]]]
                 = None) -> None:

        # define all the model stuff needed for epoch
        self._model: UnifiedNetwork = model
        self._train_loader: DataLoader = train_loader
        self._eval_loader: DataLoader = eval_loader
        self._optimizer: OptimizerType = optimizer
        self._criterion: nn.Module = criterion
        self._device = torch.device(device)
        self._scheduler: Optional[SchedulerType] = scheduler

        # out-source logging of loss, accuracy, and the confusion matrix
        self._logger: Optional[EventPublisher[EpochLogType]] = logger
        # out-source model saving
        self._saver: Optional[EventPublisher[tuple[int, UnifiedNetwork]]]\
            = saver
        # variable for confusion matrix construction
        self._num_classes: int = num_classes

    def run_train(self) -> StatType:
        """
        Trains the model for one epoch and report loss, accuracy, and
        the confusion matrix.
        :return: training loss, accuracy, confusion matrix
        """
        self._model.train()
        running_loss = 0.0
        cm = ConfusionMatrix(num_classes=self._num_classes,
                             device=self._device)
        total = 0

        for images, labels in self._train_loader:
            # push data to device (can be CPU or CUDA-capable GPU)
            imgs = images.to(self._device, non_blocking=True)
            lbls = labels.to(self._device, non_blocking=True)

            # zero out gradients
            self._optimizer.zero_grad()

            # compute logits and evaluate batch loss for this model
            # on this epoch using true labels
            logits = self._model(imgs)
            loss = self._criterion(logits, lbls)

            # apply gradient modification
            loss.backward()
            self._optimizer.step()

            # update confusion matrix
            predictions = logits.argmax(dim=1)
            cm.update(predictions, lbls)

            # accumulate loss for this epoch
            running_loss += loss.item() * imgs.size(0)

            # accumulates how many images data loader goes through
            total += imgs.size(0)

        if self._scheduler:
            self._scheduler.step()

        # return statistics of this epoch
        return (running_loss / total,
                cm.get_accuracy(),
                cm.get_recall_norm().detach().cpu())

    @torch.no_grad()
    def run_eval(self) -> StatType:
        """
        Evaluates the model for one epoch and report loss, accuracy, and
        the confusion matrix.
        :return: evaluation loss, accuracy, confusion matrix
        """
        self._model.eval()
        running_loss = 0.0
        cm = ConfusionMatrix(num_classes=self._num_classes,
                             device=self._device)
        total = 0

        for images, labels in self._eval_loader:
            # push data to device (can be CPU or CUDA-capable GPU)
            imgs = images.to(self._device, non_blocking=True)
            lbls = labels.to(self._device, non_blocking=True)

            # compute logits for this model
            # on this epoch using true labels
            logits = self._model(imgs)

            # update confusion matrix
            predictions = logits.argmax(dim=1)
            cm.update(predictions, lbls)

            # accumulate loss for this epoch
            running_loss += (self._criterion(logits, lbls).item()
                             * imgs.size(0))

            # accumulates how many images data loader goes through
            total += imgs.size(0)

        # return statistics of this epoch
        return (running_loss / total,
                cm.get_accuracy(),
                cm.get_recall_norm().detach().cpu())

    def loop(self, epoch_limit: int) -> None:
        """
        Method to train and evaluate a model for many epochs, each epoch
        with metrics (loss, accuracy, recall confusion matrix) reported
        to the logger.
        :param epoch_limit: number of epochs to loop
        :return: None
        """
        self._model.to(self._device)
        total_epochs = epoch_limit * 2

        for epoch in range(total_epochs):
            if epoch % 2:
                epoch_type = 'train'
                epoch_stats = self.run_train()
            else:
                epoch_type = 'eval'
                epoch_stats = self.run_eval()

            actual_epoch = (epoch // 2) + 1
            if self._logger:
                self._logger.publish({"epoch_num": actual_epoch,
                                      "epoch_type": epoch_type,
                                      "epoch_stats": epoch_stats})

            # trigger every actual epoch step
            if self._saver and (not epoch % 2):
                self._saver.publish((actual_epoch, self._model))


def create_criterion_data(crit_name: str, crit: nn.Module) \
        -> dict:
    """
    From a criterion name and a criterion module, make a dictionary
    that contains the criterion name (used to identify the criterion),
    and the criterion state dict.
    :param crit_name: parsable name given to the criterion
    :param crit: criterion module itself
    :return:
    """
    return {
        'criterion_name': crit_name,
        'criterion_state_dict': crit.state_dict()
    }


def to_cpu_state_dict(state_dict: dict) -> dict:
    """
    Go over a state dict and make sure it's all CPU tensors for
    device-agnostic behavior. Intended to be used with the model state_dict
    :param state_dict: state dict of Tensors
    :return: state dict in CPU
    """
    return {k: v.cpu() for k, v in state_dict.items()}


def create_checkpoint_dict(model: UnifiedNetwork,
                           optimizer: torch.optim.Optimizer,
                           criterion_data: dict, metadata: dict) -> dict:
    """
    From a model, optimizer, and criterion data dictionary
    (plus other metadata), make a dictionary containing data
    about each module that is save-able with PyTorch
    :param model: UnifiedNetwork model
    :param optimizer: Optimizer
    :param criterion_data: criterion data dictionary
    :param metadata: additional data in dictionary form
    :return: dictionary containing state data for the model, optimizer,
    criterion and metadata
    """
    model_dict = model.create_model_dict()

    optimizer_dict = {
        'optimizer_name': optimizer.__class__.__name__,
        'optimizer_state_dict': optimizer.state_dict()
    }

    return {
        "model_data": model_dict,
        "optimizer_data": optimizer_dict,
        "criterion_data": criterion_data,
        "metadata": metadata
    }


def load_checkpoint_data(filepath: str) -> dict:
    """
    From a checkpoint file, load it as a state dict to be
    loaded to associated parameters.
    :param filepath: filepath of the model weight file
    :return: state dict of parameters
    """
    # device is CPU because device-agnostic nature
    return torch.load(filepath, map_location=torch.device('cpu'))
