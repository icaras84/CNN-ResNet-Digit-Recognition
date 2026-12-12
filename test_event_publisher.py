"""
William Phomphakdee
CSE 163

This file tests the EventPublisher class to ensure that
the publisher-subscriber pattern is working.
"""

import os

import event_publisher as ep


class TestAccumulator:
    """
    This class stores an internal counter.
    """
    def __init__(self) -> None:
        self.counter = 0

    def increment(self, step: int) -> None:
        """
        Increments the counter by a step count.
        :param step: how much to increment by
        :return: None
        """
        self.counter += step

    def decrement(self, step: int) -> None:
        """
        Decrements the counter by a step count.
        :param step: how much to decrement by
        :return: None
        """
        self.counter -= step

    def reset(self, _: int) -> None:
        """
        Resets the counter to 0.
        :param _: ignored
        :return: None
        """
        self.counter = 0


def test_accumulator() -> None:
    """
    Tests the TestAccumulator class to ensure that
    this class is working to then test the EventPublisher class
    with.
    :return: None
    """
    acc = TestAccumulator()

    acc.increment(1)
    assert acc.counter == 1

    acc.decrement(5)
    assert acc.counter == -4

    acc.reset(1)
    assert acc.counter == 0


def test_publisher() -> None:
    """
    Tests the EventPublisher class.
    :return: None
    """
    publisher = ep.EventPublisher()
    accumulator = TestAccumulator()

    # subscribe 1 increment method
    publisher.subscribe(accumulator.increment)
    publisher.publish(1)
    assert accumulator.counter == 1

    # subscribe 1 decrement method
    # this effectively cancels out any prior
    # increment method sub
    publisher.subscribe(accumulator.decrement)
    publisher.publish(2)
    assert accumulator.counter == 1

    # subscribe another increment method
    # this effectively is just one increment
    # on publish
    publisher.subscribe(accumulator.increment)
    publisher.publish(1)
    assert accumulator.counter == 2.0

    # subscribe a reset method
    # since subscribers are notified in order
    # of subscription, the reset is the last executed
    # thus resetting the counter to 0
    publisher.subscribe(accumulator.reset)
    publisher.publish(1)
    assert accumulator.counter == 0


def main() -> None:
    """
    Tests the TestAccumulator class and EventPublisher class.
    :return:
    """
    test_accumulator()
    test_publisher()
    print(f"{os.path.basename(__file__)}: All tests passed.")


if __name__ == "__main__":
    main()
