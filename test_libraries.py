"""
William Phomphakdee
CSE 163

This file is a script for testing the modules installed with
pip commands in the README.md file. This is important to verify that
all external libraries are installed.
"""


import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import pyarrow as pa
import numpy as np
import torch
import os


def test_modules() -> None:
    """
    Run this method to validate that all external libraries are installed
    """

    # test both pandas and numpy through running them
    test_data = {'x': np.linspace(-2, 2, 100)}
    # points along a parabola
    test_data['py'] = test_data['x']**2
    test_data['vy'] = 2 * test_data['x']

    test_data_frame = pd.DataFrame(test_data)
    print(test_data_frame)

    # test both seaborn and matplotlib
    sns.relplot(x='x', y='py', data=test_data_frame, kind='line')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.title('Parabola')

    if not os.path.exists('./data/test_result/'):
        os.makedirs('./data/test_result/')

    plt.savefig('./data/test_result/parabola.png')

    # test pytorch
    x = torch.rand(5, 3)
    print(x)

    print(pa.__version__)


def main() -> None:
    """
    Run this method to validate that all external libraries are installed.
    :return: None
    """
    test_modules()
    print(f"{os.path.basename(__file__)}: All tests passed.")


if __name__ == "__main__":
    main()
