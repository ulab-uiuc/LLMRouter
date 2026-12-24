import pytest

from llmrouter.evaluation.batch_evaluator import _eval_gsm8k
from llmrouter.utils.evaluation import calculate_task_performance


@pytest.mark.parametrize("prediction, ground_truth, expected", [
    ("So the new bill is $35.00.", "#### 35", 1.0),
    ("Ian pays $35 in total, including the tip, delivery, and food.", "#### 35", 1.0),
    ("The answer is 1,250.", "#### 1250", 1.0),
    ("She has -3 apples left.", "#### -3", 1.0),
    ("Each one costs 1.5 dollars.", "#### 15", 0.0),
    ("The total is 3500.", "#### 35", 0.0),
    ("I don't know.", "#### 35", 0.0),
])
def test_gsm8k_compares_numbers(prediction, ground_truth, expected):
    assert calculate_task_performance(prediction, ground_truth, "gsm8k") == expected
    assert _eval_gsm8k(prediction, ground_truth) == expected
