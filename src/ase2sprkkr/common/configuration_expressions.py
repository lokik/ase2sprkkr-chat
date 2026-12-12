"""Composable, pickleable callbacks over a runtime configuration.

Value paths are relative to the configuration root. A string supplied as
the first operand of a comparison or First denotes a value path; other
strings are literal values. Callables receive the current runtime item.
"""

from functools import partial
from operator import eq, gt


def _evaluate(value, item):
    return value(item) if callable(value) else value


def _expression(function, description, *args, **kwargs):
    expression = partial(function, *args, **kwargs)
    expression.__doc__ = description
    return expression


def _describe(value):
    if callable(value):
        return getattr(value, "__doc__", None) or "<function>"
    return str(value)


def _value(path, item, *, allow_dangerous, default):
    try:
        option = item._root[path]
    except KeyError:
        if default is ...:
            raise
        return default
    return option(allow_dangerous=allow_dangerous)


def Value(path, *, allow_dangerous=False, default=...):
    """Create an expression reading an effective option value.

    Parameters
    ----------
    path : str
        Root-relative dotted option path.
    allow_dangerous : bool, optional
        Whether to include dangerous values. By default, they evaluate to None.
    default : object, optional
        Value returned if the option path does not exist. Otherwise raise KeyError.

    Returns
    -------
    callable
        Expression accepting the current runtime configuration item.
    """
    return _expression(_value, path, tuple(path.split(".")),
                       allow_dangerous=allow_dangerous, default=default)


def _is_set(path, item, *, explicit, allow_dangerous):
    try:
        option = item._root[path]
    except KeyError:
        return False
    if explicit:
        return option.is_set() and (allow_dangerous or not option.is_dangerous())
    return option(allow_dangerous=allow_dangerous) is not None


def IsSet(path, *, explicit=False, allow_dangerous=False):
    """Test whether an option has a value.

    Parameters
    ----------
    path : str
        Root-relative dotted option path. Missing paths do not match.
    explicit : bool, optional
        Test stored presence instead of the effective value, without
        evaluating defaults or results.
    allow_dangerous : bool, optional
        Whether dangerous values count as set.

    Returns
    -------
    callable
        Predicate accepting the current runtime configuration item.
    """
    description = f"{path} is {'explicitly ' if explicit else ''}set"
    return _expression(_is_set, description, tuple(path.split(".")),
                       explicit=explicit, allow_dangerous=allow_dangerous)


def _source(value, *, default=...):
    return Value(value, default=default) if isinstance(value, str) else value


def _compare(op, left, right, item):
    return bool(op(_evaluate(left, item), _evaluate(right, item)))


def Equal(left, right):
    """Compare scalar values; a string on the left denotes an option path."""
    left = _source(left)
    return _expression(_compare, f"{_describe(left)} == {_describe(right)}", eq, left, right)


def Greater(left, right):
    """Test left > right, using the same operands as Equal."""
    left = _source(left)
    return _expression(_compare, f"{_describe(left)} > {_describe(right)}", gt, left, right)


def _in(value, values):
    return value is not None and value in values


def In(value, values):
    """Test membership of an effective scalar value in a collection.

    Parameters
    ----------
    value : str or callable or object
        Root-relative option path, expression, or literal value.
        Missing paths, unset values and excluded dangerous values do not match.
    values : collection or callable
        Collection of allowed values, or an expression returning it.

    Returns
    -------
    callable
        Predicate accepting the current runtime configuration item.
    """
    value = _source(value, default=None)
    return _expression(_compare, f"{_describe(value)} in {_describe(values)}", _in, value, values)


def _first(source, fallback, item):
    values = _evaluate(source, item)
    if values is None or len(values) == 0:
        return _evaluate(fallback, item)
    return values[0]


def First(source, fallback=None):
    """Create an expression returning the first element of a sequence.

    Parameters
    ----------
    source : str or callable or sequence
        Root-relative option path, expression, or literal sequence.
    fallback : object or callable, optional
        Value or expression used when the sequence is missing or empty.

    Returns
    -------
    callable
        Expression accepting the current runtime configuration item.
    """
    source = _source(source)
    return _expression(_first, f"First of {_describe(source)}", source, fallback)


def _if(condition, yes, no, item):
    return _evaluate(yes if _evaluate(condition, item) else no, item)


def If(condition, yes, no):
    """Evaluate only the selected branch; literal strings stay literal."""
    description = _describe(condition)
    if yes is None:
        description = None if no is None else f"{_describe(no)} (unless {description})"
    elif no is None:
        description = f"{_describe(yes)} (if {description})"
    else:
        description = f"{_describe(yes)} (if {description}, otherwise {_describe(no)})"
    return _expression(_if, description, condition, yes, no)


def Not(condition):
    return If(condition, False, True)


def _logical(op, conditions, item):
    return op(_evaluate(condition, item) for condition in conditions)


def And(*conditions):
    return _expression(_logical, " and ".join(f"({_describe(c)})" for c in conditions), all, conditions)


def Or(*conditions):
    return _expression(_logical, " or ".join(f"({_describe(c)})" for c in conditions), any, conditions)
