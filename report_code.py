"""
William Phomphakdee
CSE 163

This file contains methods to analyze metrics of both a
CNN and a ResNet model, plus an extra compact model.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt

PARQUET_ROOT = "./data/models/"
FIGURE_ROOT = "./data/figures/"
REPORT_LOG_ROOT = "./data/report_logs/"
DATASET = './data/csv/train.csv'
EPS = 1e-12
EVAL_SPLIT = 0.2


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


def create_visualization(data: pd.DataFrame, model_type: str,
                         axes: list[plt.Axes]) -> None:
    """
    This function creates a visualization of the model metrics DataFrame
    :param data: model metrics DataFrame
    :param model_type: model name
    :param axes: list of axes objects
    :return: None
    """
    epoch = 'epoch_num'
    acc = 'epoch_accuracy'

    eval_set = data[data['epoch_type'] == 'eval'][[epoch, acc]]
    train_set = data[data['epoch_type'] == 'train'][[epoch, acc]]
    diff_set = train_set.copy()
    diff_set['acc_gap'] = (train_set[acc].to_numpy() -
                           eval_set[acc].to_numpy())

    ax1, ax2, ax3 = axes

    sns.barplot(data=train_set, ax=ax1, x=epoch, y=acc)
    ax1.set(xlabel='Epoch', ylabel='Accuracy')
    ax1.set_title(f'{model_type} Train Accuracy per Epoch')

    sns.barplot(data=eval_set, ax=ax2, x=epoch, y=acc)
    ax2.set(xlabel='Epoch', ylabel='Accuracy')
    ax2.set_title(f'{model_type} Eval Accuracy per Epoch')

    sns.barplot(data=diff_set, ax=ax3, x=epoch, y='acc_gap')
    ax3.set(xlabel='Epoch', ylabel='Accuracy Gap')
    ax3.set_title(f'{model_type} Accuracy Difference per Epoch')


def accuracy_comparison(df_cnn: pd.DataFrame, df_resnet: pd.DataFrame,
                        df_compact_res: pd.DataFrame,
                        df_compact_cnn: pd.DataFrame) -> None:
    """
    Create an accuracy comparison plot.
    :param df_cnn: CNN DataFrame
    :param df_resnet: ResNet DataFrame
    :param df_compact_res: Compact ResNet DataFrame
    :param df_compact_cnn: Compact CNN DataFrame
    :return: None
    """
    cnn_fig, cnn_axes = plt.subplots(nrows=1, ncols=3, figsize=(10, 5))
    res_fig, res_axes = plt.subplots(nrows=1, ncols=3, figsize=(10, 5))
    cres_fig, cres_axes = plt.subplots(nrows=1, ncols=3, figsize=(10, 5))
    ccnn_fig, cccn_axes = plt.subplots(nrows=1, ncols=3, figsize=(10, 5))

    create_visualization(df_cnn, 'CNN', axes=cnn_axes)
    create_visualization(df_resnet, 'ResNet', axes=res_axes)
    create_visualization(df_compact_res, 'Compact ResNet', axes=cres_axes)
    create_visualization(df_compact_cnn, 'Compact CNN', axes=cccn_axes)

    cnn_fig.savefig(f'{FIGURE_ROOT}cnn_accuracy_plots.png')
    res_fig.savefig(f'{FIGURE_ROOT}res_accuracy_plots.png')
    cres_fig.savefig(f'{FIGURE_ROOT}compact_res_accuracy_plots.png')
    ccnn_fig.savefig(f'{FIGURE_ROOT}compact_cnn_accuracy_plots.png')


def get_peak_accuracy(data: pd.DataFrame) -> tuple:
    """
    Get the peak accuracy of the model metrics DataFrame and at what epoch.
    :param data: model metrics DataFrame
    :return: epoch, peak accuracy
    """
    mask1 = data['epoch_type'] == 'eval'
    mask2 = data['epoch_type'] == 'train'
    masked1 = data[mask1]
    masked2 = data[mask2]
    idx_max = masked1['epoch_accuracy'].idxmax()

    # eval accuracy
    max_acc = masked1.loc[idx_max]['epoch_accuracy']
    # train accuracy
    train_acc = masked2.loc[idx_max - 1]['epoch_accuracy']

    return (masked1.loc[idx_max]['epoch_num'],
            max_acc, train_acc - max_acc)


def get_recall_matrix(data: pd.DataFrame, epoch_type: str, epoch_num: int)\
        -> np.ndarray:
    """
    Return the recall confusion matrix of a specified epoch.
    :param data: metrics data
    :param epoch_type: 'train' or 'eval'
    :param epoch_num: the epoch to query
    :return: a 1 channel 3D matrix
    """
    mask = data['epoch_type'] == epoch_type
    mask &= data['epoch_num'] == epoch_num
    return data[mask]["epoch_confusion_matrix"].to_numpy()


def recall_off_sig(matrix: np.ndarray, num_classes: int = 10)\
        -> list[tuple[int, float]]:
    """
    This function gets the most significant value per row (that is not the
    diagonal), and returns a list of tuples indicating which column and what
    the number is per row.
    :param matrix: Recall matrix
    :param num_classes: number of classes; defaults to 10
    :return: list of tuples (column number, the element)
    """
    off_diag = matrix.copy()
    output = []

    # make sure all the diagonals are the smallest non-positive
    for i in range(num_classes):
        off_diag[i][i] = 0

    row_max = off_diag.argmax(axis=1)

    for idx, ele in enumerate(row_max):
        output.append((ele, off_diag[idx][ele]))

    return output


def recall_summary(model_name: str, matrix: np.ndarray) -> str:
    """
    Create a summary of the recall matrix and return a string version.
    :param model_name: model to attribute the data to
    :param matrix: confusion matrix (3D, 1 channel)
    :return: log string
    """
    out = ''
    for actual_digit, row in enumerate(matrix):
        out += f'{model_name} misclassification of {actual_digit}:\n'
        for predicted, col in enumerate(row):
            out += f'\t{predicted}: {col * 100}%\n'
    return out


def log_recall_results(filepath: str, model_name: str, data: pd.DataFrame)\
        -> None:
    """
    A function to compile and write a log about the given model's recall
    matrix, saving into a file.
    :param filepath: file to save into (overwrites)
    :param model_name: model to be attributed to
    :param data: metric data
    :return: None
    """
    peak_epoch = get_peak_accuracy(data)[0]
    recall_cm_eval = get_recall_matrix(data, 'eval', peak_epoch)[0]
    counts = count_dataset()
    recovered = recall_to_count_est(counts, recall_cm_eval, EVAL_SPLIT)
    chi, cramer = recall_chi_square(recovered)
    off_diag_sig = recall_off_sig(recall_cm_eval)

    to_write = f'Chi-Square: {chi}; Cramer: {cramer}\n'

    for idx, ele in enumerate(off_diag_sig):
        to_write += f'Digit {idx} misclassifies to {ele[0]}'
        to_write += f': {ele[1] * 100}%\n'

    to_write += recall_summary(model_name, recall_cm_eval)
    folders = Path(filepath)
    folders.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(to_write)


def recall_logs(df_cnn: pd.DataFrame, df_resnet: pd.DataFrame,
                df_compact_res: pd.DataFrame,
                df_compact_cnn: pd.DataFrame) -> None:
    """
    Make recall logs of every model.
    :param df_cnn: metrics DataFrame
    :param df_resnet: metrics DataFrame
    :param df_compact_res: metrics DataFrame
    :param df_compact_cnn: metrics DataFrame
    :return: None
    """
    log_recall_results(REPORT_LOG_ROOT + 'cnn_recall.txt',
                       'CNN', df_cnn)
    log_recall_results(REPORT_LOG_ROOT + 'resnet_recall.txt',
                       'ResNet', df_resnet)
    log_recall_results(REPORT_LOG_ROOT + 'compact_res_recall.txt',
                       'Compact ResNet', df_compact_res)
    log_recall_results(REPORT_LOG_ROOT + 'compact_cnn_recall.txt',
                       'Compact CNN', df_compact_cnn)


def count_dataset() -> pd.Series[int]:
    """
    Count the number of rows in the dataset.
    :return: the number of rows in the dataset
    """
    data = pd.read_csv(DATASET)
    return data.groupby('label')['pixel0'].count()


def recall_to_count_est(counts: pd.Series, recall: np.ndarray,
                        split: float, num_classes: int = 10) -> np.ndarray:
    """
    From a Series of counts and a row-normalized recall confusion matrix,
    recover the count for each element in the matrix and return it.
    :param counts: Series of counts of samples per class
    :param recall: recall confusion matrix
    :param split: train/eval split
    :param num_classes: the number of classes that the recall matrix works on
    :return: an un-normalized recall matrix
    """
    target_rows = np.round(counts.to_numpy() * split)

    recovered = recall.astype(np.float64) * target_rows[:, None]
    rounded = recovered.round()

    diffs = target_rows - rounded.sum(axis=1)
    rounded[np.arange(num_classes), rounded.argmax(axis=1)] += diffs
    return rounded


def recall_chi_square(counts: np.ndarray, num_classes: int = 10) -> tuple:
    """
    Compute the chi-square value for an un-normalized recall matrix plus
    the Cramer's V value and return those values.
    :param counts: un-normalized recall matrix
    :param num_classes: number of classes (for Cramer's V)
    :return: tuple of Chi-Square value and Cramer's V value
    """
    total = counts.sum()
    row_totals = counts.sum(axis=1, keepdims=True)
    col_totals = counts.sum(axis=0, keepdims=True)
    expected = np.maximum((row_totals * col_totals) / total, EPS)

    valid = expected > 0
    chi2 = np.sum(((counts[valid] - expected[valid]) ** 2) / expected[valid])
    cramers_v = np.sqrt(chi2 / (total * (num_classes - 1)))
    return chi2, cramers_v


def main() -> None:
    """
    Main function that runs all report_code functions.
    :return: None
    """
    # paths to the parquet files
    cnn_path = PARQUET_ROOT + 'cnn/metrics/cnn_metrics.parquet'
    resnet_path = PARQUET_ROOT + 'resnet/metrics/resnet_metrics.parquet'
    compact_res_path = PARQUET_ROOT + ('compact_res/metrics/'
                                       'compact_res_metrics.parquet')
    compact_cnn_path = PARQUET_ROOT + ('compact_cnn/metrics/'
                                       'compact_cnn_metrics.parquet')

    # have pandas read the parquet files as dataframes
    df_cnn = parquet_to_dataframe(parquet_path=cnn_path)
    df_resnet = parquet_to_dataframe(parquet_path=resnet_path)
    df_compact_res = parquet_to_dataframe(parquet_path=compact_res_path)
    df_compact_cnn = parquet_to_dataframe(parquet_path=compact_cnn_path)

    # generate and save an accuracy comparison plot
    accuracy_comparison(df_cnn, df_resnet, df_compact_res, df_compact_cnn)

    cnn_peak = get_peak_accuracy(df_cnn)
    resnet_peak = get_peak_accuracy(df_resnet)
    compact_res_peak = get_peak_accuracy(df_compact_res)
    compact_cnn_peak = get_peak_accuracy(df_compact_cnn)

    print('Format: Epoch, Accuracy, Train and Eval Difference')
    print(f'CNN peak accuracy stats:            {cnn_peak}')
    print(f'Compact CNN peak accuracy stats:    {compact_cnn_peak}')
    print(f'ResNet peak accuracy stats:         {resnet_peak}')
    print(f'Compact ResNet peak accuracy stats: {compact_res_peak}')

    recall_logs(df_cnn, df_resnet, df_compact_res, df_compact_cnn)


if __name__ == "__main__":
    main()
