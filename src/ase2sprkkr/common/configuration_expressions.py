"""Composable, pickleable callbacks over a runtime configuration.

Value paths are relative to the configuration root. A string supplied as
the first operand of a comparison or First denotes a value path; other
strings are literal values. Callables receive the current runtime item.
"""

from functools import partial
from operator import eq, gt

from .dangerous_values import DangerousValue


def _evaluate(value, item):
    return value(item) if callable(value) else value


def _value(path, item, *, unpack=True):
    return item._root[path](unpack=unpack)


def Value(path):
    """Read an option's effective value at a root-relative dotted path."""
    return partial(_value, tuple(path.split(".")))


def _source(value):
    return Value(value) if isinstance(value, str) else value


def _compare(op, left, right, item):
    return bool(op(_evaluate(left, item), _evaluate(right, item)))


def Equal(left, right):
    """Compare scalar values; a string on the left denotes an option path."""
    return partial(_compare, eq, _source(left), right)


def Greater(left, right):
    """Test left > right, using the same operands as Equal."""
    return partial(_compare, gt, _source(left), right)


def _first(source, fallback, item):
    values = _evaluate(source, item)
    if values is None or isinstance(values, DangerousValue) or len(values) == 0:
        return _evaluate(fallback, item)
    return values[0]


def First(source, fallback=None):
    """First element of a sequence, or the evaluated fallback if empty or dangerous."""
    if isinstance(source, str):
        source = partial(_value, tuple(source.split(".")), unpack=False)
    return partial(_first, source, fallback)


def _if(condition, yes, no, item):
    return _evaluate(yes if _evaluate(condition, item) else no, item)


def If(condition, yes, no):
    """Evaluate only the selected branch; literal strings stay literal."""
    return partial(_if, condition, yes, no)


def Not(condition):
    return If(condition, False, True)


def _logical(op, conditions, item):
    return op(_evaluate(condition, item) for condition in conditions)


def And(*conditions):
    return partial(_logical, all, conditions)


def Or(*conditions):
    return partial(_logical, any, conditions)
