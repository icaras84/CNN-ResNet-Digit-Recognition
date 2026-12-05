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
    confusion_matrix = (stats[2]
                        .numpy().astype(np.float64).flatten())
    return {
        "epoch_num": epoch_metric['epoch_num'],
        "epoch_type": epoch_metric['epoch_type'],
        "epoch_stats": (stats[0], stats[1], confusion_matrix)
    }


class MetricLogger:
    def __init__(self) -> None:
        self._metrics: list[ml.EpochLogType] = []

    def add_metric(self, metric: ml.EpochLogType) -> None:
        self._metrics.append(metric)

    def __str__(self) -> str:
        return str(self._metrics)

    def to_dataframe(self) -> pd.DataFrame:
        data = []
        for metric in self._metrics:
            data.append(to_unfolded(metric))

        df = pd.DataFrame(data)
        return df

    def save_as_parquet(self, path: str) -> None:
        df = self.to_dataframe()
        df.to_parquet(path)


def main() -> None:
    pass


if __name__ == '__main__':
    main()