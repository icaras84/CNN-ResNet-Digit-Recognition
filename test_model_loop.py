"""
William Phomphakdee
CSE 163

This file only partially test model_loop since everything
else in the file direct deals with the ML model. The focus
of this test is the ConfusionMatrix class except the update
method due to it interacting with the ML models.
"""
import numpy as np
import torch

import model_loop as ml

import os


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_constructor() -> None:
    """
    Test the constructor for the ml.ConfusionMatrix class.
    This is because PyTorch allocates the Tensor to the
    target device.
    :return: None
    """
    cm1 = ml.ConfusionMatrix(2, DEVICE)
    assert cm1._confusion_matrix is not None
    assert cm1._confusion_matrix.shape == (2, 2)

    cm2 = ml.ConfusionMatrix(5, DEVICE)
    assert cm2._confusion_matrix is not None
    assert cm2._confusion_matrix.shape == (5, 5)

    cm3 = ml.ConfusionMatrix(10, DEVICE)
    assert cm3._confusion_matrix is not None
    assert cm3._confusion_matrix.shape == (10, 10)


def test_get_raw_confusion_matrix() -> None:
    """
    Test the get_raw_confusion_matrix method.
    :return: None
    """
    cm1 = ml.ConfusionMatrix(10, DEVICE)
    expected = torch.zeros((10, 10), dtype=torch.int64, device=DEVICE)
    assert torch.equal(cm1.get_raw_confusion_matrix(), expected)

    cm2 = ml.ConfusionMatrix(5, DEVICE)
    expected = torch.zeros((5, 5), dtype=torch.int64, device=DEVICE)
    assert torch.equal(cm2.get_raw_confusion_matrix(), expected)

    cm3 = ml.ConfusionMatrix(10, DEVICE)
    expected = torch.zeros((10, 10), dtype=torch.int64, device=DEVICE)
    assert torch.equal(cm3.get_raw_confusion_matrix(), expected)


def test_accuracy() -> None:
    """
    Test the accuracy method.
    :return: None
    """
    cm1 = ml.ConfusionMatrix(10, DEVICE)

    # rig the confusion matrix to be an identity matrix for
    # a known accuracy value
    cm1._confusion_matrix = torch.eye(10, dtype=torch.int64, device=DEVICE)

    # an identity matrix is basically the result of a model
    # that perfectly predicts the actual labels
    assert cm1.get_accuracy() == 1.0


def test_precision() -> None:
    """
    Test the precision normalization method.
    :return: None
    """
    cm1 = ml.ConfusionMatrix(10, DEVICE)
    cm1._confusion_matrix = torch.eye(10, dtype=torch.int64, device=DEVICE)

    expected = torch.eye(10, dtype=torch.int64, device=DEVICE)
    assert torch.equal(cm1.get_precision_norm(), expected)

    cm2 = ml.ConfusionMatrix(2, DEVICE)
    cm2._confusion_matrix = torch.from_numpy(
        np.array([[0, 0], [1, 1]])
    )

    # precision is column-wise normalization
    expected = torch.from_numpy(
        np.array([[0, 0], [1, 1]])
    )
    assert torch.equal(cm2.get_precision_norm(), expected)


def test_recall() -> None:
    """
    Test the recall normalization method.
    :return: None
    """
    cm1 = ml.ConfusionMatrix(10, DEVICE)
    cm1._confusion_matrix = torch.eye(10, dtype=torch.int64, device=DEVICE)

    expected = torch.eye(10, dtype=torch.int64, device=DEVICE)
    assert torch.equal(cm1.get_recall_norm(), expected)

    cm2 = ml.ConfusionMatrix(2, DEVICE)
    cm2._confusion_matrix = torch.from_numpy(
        np.array([[0, 0], [2, 2]])
    )

    # recall is row-wise normalization
    expected = torch.from_numpy(
        np.array([[0, 0], [0.5, 0.5]])
    )
    assert torch.equal(cm2.get_recall_norm(), expected)


def test_overall_norm() -> None:
    """
    Test the overall confusion matrix normalization method.
    :return: None
    """
    cm1 = ml.ConfusionMatrix(10, DEVICE)
    cm1._confusion_matrix = torch.eye(10, dtype=torch.int64, device=DEVICE)

    # in overall norm, sum all elements and divide by them
    # each diagonal is 1/10
    expected = torch.eye(10, dtype=torch.float64, device=DEVICE) / 10
    assert torch.equal(cm1.get_overall_norm(), expected)


def main() -> None:
    """
    Main function that runs all the tests.
    :return: None
    """
    test_constructor()
    test_get_raw_confusion_matrix()
    test_accuracy()
    test_precision()
    test_recall()
    test_overall_norm()
    print(f"{os.path.basename(__file__)}: All tests passed.")


if __name__ == "__main__":
    main()
