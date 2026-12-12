"""
William Phomphakdee
CSE 163

This file partially tests the report code due to time constraints.
Methods tested:
- count_dataset
- recall_to_count_est
- recall_chi_square
- recall_summary
- recall_off_sig
- get_recall_matrix
- get_peak_accuracy
"""
import os
import math
import report_code as rc
import numpy as np
import pandas as pd


def test_count_dataset() -> None:
    """
    Tests the count_dataset function.
    :return:
    """
    series = rc.count_dataset()

    # we know in total that the dataset has
    # 42k rows and I don't want to count the dataset by hand
    assert series.sum() == 42000


def test_recall_to_count_est() -> None:
    """
    Tests the recall_to_count_est function.
    :return: None
    """
    d = {"a": 1, "b": 2, "c": 3}
    fake_counts = pd.Series(data=d, index=["a", "b", "c"])
    fake_recall = np.eye(3, dtype=float)

    expected_recall_matrix = np.array([[1, 0, 0], [0, 2, 0], [0, 0, 3]])
    actual = rc.recall_to_count_est(fake_counts, fake_recall, 1, 3)
    assert np.array_equal(actual, expected_recall_matrix)


def test_recall_chi_square() -> None:
    """
    Test the recall_chi_square function.
    :return: None
    """
    count_matrix = np.eye(3, dtype=float)

    # chi value for identity matrix
    expected_chi = 3 * 2
    # expected cramer's V
    expected_cramer = 1
    actual = rc.recall_chi_square(count_matrix, 3)

    assert math.isclose(actual[0], expected_chi)
    assert math.isclose(actual[1], expected_cramer)


def test_recall_summary() -> None:
    """
    Test the recall_summary function.
    :return: None
    """
    fake_recall = np.eye(3, dtype=float)
    expected = 'test misclassification of 0:\n'

    expected += '\t0: 100.0%\n'
    expected += '\t1: 0.0%\n'
    expected += '\t2: 0.0%\n'

    expected += 'test misclassification of 1:\n'

    expected += '\t0: 0.0%\n'
    expected += '\t1: 100.0%\n'
    expected += '\t2: 0.0%\n'

    expected += 'test misclassification of 2:\n'
    expected += '\t0: 0.0%\n'
    expected += '\t1: 0.0%\n'
    expected += '\t2: 100.0%\n'

    actual = rc.recall_summary('test', fake_recall)

    assert expected == actual


def test_recall_off_sig() -> None:
    """
    Tests the recall_off_sig function.
    :return: None
    """
    fake_recall = np.array([[0.75, 0.25, 0], [0.1, 0.9, 0], [0, 1, 0]])
    expected_off_sig = [
        (1, 0.25),
        (0, 0.1),
        (1, 1.0)
    ]

    actual = rc.recall_off_sig(fake_recall, 3)
    assert expected_off_sig == actual


def test_get_recall_matrix(fake_data: pd.DataFrame) -> None:
    """
    Tests the get_recall_matrix function.
    :param fake_data: fake dataframe defined in main.
    :return: None
    """
    expected1 = np.array([1, 2, 3])
    expected2 = np.array([4, 5, 6])
    expected3 = np.array([7, 8, 9])
    expected4 = np.array([10, 11, 12])

    actual1 = rc.get_recall_matrix(fake_data, 'train', 0)
    actual2 = rc.get_recall_matrix(fake_data, 'eval', 0)
    actual3 = rc.get_recall_matrix(fake_data, 'train', 1)
    actual4 = rc.get_recall_matrix(fake_data, 'eval', 1)

    assert np.array_equal(expected1, actual1[0])
    assert np.array_equal(expected2, actual2[0])
    assert np.array_equal(expected3, actual3[0])
    assert np.array_equal(expected4, actual4[0])


def create_entry(epoch: int, epoch_type: str,
                 loss: float, accuracy: float,
                 confusion_matrix: np.ndarray) -> dict:
    """
    Helpful function to create a row for fake data in main
    :param epoch: epoch number
    :param epoch_type: epoch type ('train' or 'eval')
    :param loss: epoch loss
    :param accuracy: epoch accuracy
    :param confusion_matrix: epoch confusion matrix
    :return: dictionary
    """
    return {
        'epoch_num': epoch,
        'epoch_type': epoch_type,
        'epoch_loss': loss,
        'epoch_accuracy': accuracy,
        'epoch_confusion_matrix': confusion_matrix
    }


def test_create_entry() -> None:
    """
    Tests the helper function used to create rows of fake data in main.
    :return: None
    """
    expected = {
        'epoch_num': 0,
        'epoch_type': 'train',
        'epoch_loss': 1,
        'epoch_accuracy': 0,
        'epoch_confusion_matrix': np.zeros((3, 3))
    }

    actual = create_entry(0, 'train', 1, 0, np.zeros((3, 3)))

    assert expected.keys() == actual.keys()
    for v1, v2, in zip(expected.values(), actual.values()):
        if isinstance(v1, np.ndarray):
            assert np.array_equal(v1, v2)
        else:
            assert v1 == v2


def test_get_peak_accuracy(fake_data: pd.DataFrame) -> None:
    """
    Tests the get_peak_accuracy function.
    :param fake_data: fake datafrome defined in main
    :return: None
    """
    expected = (np.int64(1), np.float64(1.9), np.float64(-0.9))
    actual = rc.get_peak_accuracy(fake_data)

    assert np.isclose(expected[0], actual[0])
    assert np.isclose(expected[1], actual[1])
    assert np.isclose(expected[2], actual[2])


def main() -> None:
    """
    Main function that tests all the methods listed in file header.
    :return: None
    """
    test_count_dataset()
    test_recall_to_count_est()
    test_recall_chi_square()
    test_recall_summary()
    test_recall_off_sig()

    test_create_entry()
    fake_data = pd.DataFrame([
        create_entry(0, 'train', 1, 0, np.array([1, 2, 3])),
        create_entry(0, 'eval', 1, 0.6, np.array([4, 5, 6])),
        create_entry(1, 'train', 1, 1, np.array([7, 8, 9])),
        create_entry(1, 'eval', 1, 1.9, np.array([10, 11, 12])),
    ])

    test_get_recall_matrix(fake_data)
    test_get_peak_accuracy(fake_data)

    print(f"{os.path.basename(__file__)}: All tests passed.")


if __name__ == "__main__":
    main()
