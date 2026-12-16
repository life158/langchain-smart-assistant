import pytest

from smart_assistant.tools import safe_calculate


@pytest.mark.parametrize(
    ("expression", "expected"),
    [("1 + 2 * 3", 7), ("(10 - 3) ** 2", 49), ("-5 + 8", 3)],
)
def test_safe_calculate(expression, expected):
    assert safe_calculate(expression) == expected


@pytest.mark.parametrize("expression", ["__import__('os')", "open('x')", "2 ** 100", "1 + True"])
def test_safe_calculate_rejects_non_arithmetic_input(expression):
    with pytest.raises(ValueError):
        safe_calculate(expression)
