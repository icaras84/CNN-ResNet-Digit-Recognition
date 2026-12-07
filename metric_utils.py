"""
William Phomphakdee
CSE 163

This file contains code for training a model and evaluating,
both with metrics to be tracked.
"""


from typing import Any

import numpy as np
import pandas as pd
import model_loop as ml


def to_unfolded(epoch_metric: ml.EpochLogType)\
        -> dict[Any, Any]:
    """
    This function does some processing of epoch metrics in order to ready
    them for inputting into a dataframe.
    :param epoch_metric: epoch metric dictionary
    :return: epoch metric dictionary with confusion matrix flattened
    """
    stats = epoch_metric['epoch_stats']
    confusion_matrix = (stats[2].detach().cpu()
                        .numpy().astype(np.float64).flatten())
    return {
        "epoch_num": epoch_metric['epoch_num'],
        "epoch_type": epoch_metric['epoch_type'],
        "epoch_loss": stats[0],
        "epoch_accuracy": stats[1],
        "epoch_confusion_matrix": confusion_matrix
    }


class MetricLogger:
    """
    This class is used to log metrics from an epoch of either
    training or validation of a model from an EpochLoop.
    """
    def __init__(self) -> None:
        self._metrics: list[ml.EpochLogType] = []

    def add_metric(self, metric: ml.EpochLogType) -> None:
        """
        Appends the given metric to the metrics list.
        :param metric:
        :return:
        """
        self._metrics.append(metric)
        print("Metric added...")

    def __str__(self) -> str:
        """
        Returns the string representation of the metrics list.
        :return: string representation of the metrics list
        """
        return str(self._metrics)

    def to_dataframe(self) -> pd.DataFrame:
        """
        Returns a DataFrame containing the metrics list
        that is parquet compatible.
        :return: DataFrame containing the metrics list
        """
        data = []
        for metric in self._metrics:
            data.append(to_unfolded(metric))

        df = pd.DataFrame(data)
        return df

    def save_as_parquet(self, path: str) -> None:
        """
        Saves the metrics list as a parquet file.
        :param path: path for file to be saved
        :return: None
        """
        df = self.to_dataframe()
        df.to_parquet(path)


def parquet_to_dataframe(parquet_path: str, matrix_rows: int = 10,
                         matrix_cols: int = 10) -> pd.DataFrame:
    """
    This function reads a parquet file that is in MetricLogger format
    with flat confusion matrices and make each of them back into matrices
    of the appropriate dimensions.
    :param parquet_path: path to parquet file
    :param matrix_rows: number of rows in the confusion matrix
    :param matrix_cols: number of columns in the confusion matrix
    :return: DataFrame containing the metrics and confusion matrices
    """
    # read the parquet file
    df = pd.read_parquet(parquet_path)

    # process each flattened matrix into proper matrices
    matrix_column = 'epoch_confusion_matrix'
    matrices = np.vstack(df[matrix_column].to_numpy())
    df[matrix_column] = list(matrices.reshape(-1, matrix_rows, matrix_cols))

    return df
