"""Composable, pickleable callbacks over a runtime configuration.

Value paths are relative to the configuration root. A string supplied as
the first operand of a comparison or First denotes a value path; other
strings are literal values. Callables receive the current runtime item.
"""

from functools import partial
from operator import eq, gt


def _evaluate(value, item):
    return value(item) if callable(value) else value


def _value(path, item):
    return item._get_root_container()[path]()


def Value(path):
    return partial(_value, tuple(path.split(".")))


def _source(value):
    return Value(value) if isinstance(value, str) else value


def _compare(op, left, right, item):
    return bool(op(_evaluate(left, item), _evaluate(right, item)))


def Equal(left, right):
    return partial(_compare, eq, _source(left), right)


def Greater(left, right):
    return partial(_compare, gt, _source(left), right)


def _first(source, fallback, item):
    values = _evaluate(source, item)
    if values is None or len(values) == 0:
        return _evaluate(fallback, item)
    return values[0]


def First(source, fallback=None):
    """First element of a sequence, or the evaluated fallback if empty."""
    return partial(_first, _source(source), fallback)


def _if(condition, yes, no, item):
    return _evaluate(yes if _evaluate(condition, item) else no, item)


def If(condition, yes, no):
    return partial(_if, condition, yes, no)


def Not(condition):
    return If(condition, False, True)


def _logical(op, conditions, item):
    return op(_evaluate(condition, item) for condition in conditions)


def And(*conditions):
    return partial(_logical, all, conditions)


def Or(*conditions):
    return partial(_logical, any, conditions)
