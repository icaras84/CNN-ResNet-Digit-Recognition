"""
William Phomphakdee
CSE 163

This file contains code to test the UnifiedNetwork class.
"""


import os
import torch
import unified_network as unifn


@torch.no_grad()
def test_unified_network() -> None:
    """
    This function tests the UnifiedNetwork by creating
    a fake model (untrained) with fake specifications.
    :return: None
    """
    device = torch.device('cpu')

    stage_spec: list[unifn.StageSpec] = [
        (unifn.ConvolveNetworkBlock, 5, 1, 28, 2),
        (unifn.ConvolveNetworkBlock, 2, 28, 14, 2),
        (unifn.ConvolveNetworkBlock, 1, 14, 7, 1)
    ]

    nn_model = unifn.UnifiedNetwork(stage_spec, 10)
    nn_model.to(device)
    nn_model.eval()

    # test how many stages were created
    assert len(nn_model._stages) == len(stage_spec)

    expected_block_count = [5, 2, 1]
    actual_block_count = []

    for idx, stage in enumerate(nn_model._stages.children()):
        actual_block_count.append(len(stage))

    # test if number of blocks per stage are created
    assert actual_block_count == expected_block_count

    # this is a white blank image
    fake_input = torch.randn(1, 1, 28, 28, device=device)

    # test if the output is a 1D row-vector
    assert nn_model(fake_input).numpy().shape == (1, 10)

    # test if the output is a matrix of 20x10 since this
    # represents processing multiple images
    fake_input2 = torch.randn(20, 1, 28, 28, device=device)
    assert nn_model(fake_input2).numpy().shape == (20, 10)


def main() -> None:
    """
    Main function that runs code to test the UnifiedNetwork class.
    :return: None
    """
    test_unified_network()
    print(f"{os.path.basename(__file__)}: All tests passed.")


if __name__ == "__main__":
    main()
