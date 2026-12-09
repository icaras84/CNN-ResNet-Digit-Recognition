"""
[Insert Name Here]
CSE 163

This file contains methods to analyze metrics of both a
CNN and a ResNet model.
"""


import pandas as pd
import numpy as np


PARQUET_ROOT = "./data/parquet/"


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


"""
Insert other function code here...
"""


def main() -> None:
    """
    Main function that runs all report_code functions.
    :return: None
    """
    # parquet files are stored in the '/data/parquet/' folder
    cnn_path = PARQUET_ROOT + 'cnn_metrics.parquet'
    resnet_path = PARQUET_ROOT + 'resnet_metrics.parquet'

    # have pandas read the parquet files as dataframes
    df_cnn = parquet_to_dataframe(parquet_path=cnn_path)
    df_resnet = parquet_to_dataframe(parquet_path=resnet_path)


if __name__ == "__main__":
    main()
