"""Definition of value in configuration/output files,
that is generated from other values"""

from .configuration_definitions import RealItemDefinition
from .value_definitions import InheritingValueModifier
from .decorators import add_to_signature
from .options import Option
from .grammar_types import Integer
import copy
import numpy as np
import pyparsing as pp
from .parsing_results import ValidateKey
from typing import Any, Callable, List, Optional, Union
from .warnings import DataValidityError
from .configuration_transaction import ConfigurationTransaction


_NO_KEY = object()


def _validate_length(option: Option, why: str) -> List[DataValidityError]:
    """Validate the derived length and agreement with all sources."""
    container = option._container
    length = False
    if why == "parse":
        parsed = container._parsed_values
        if parsed is not None:
            length = parsed.checks.get(option.name, False)
    first = None
    issues = []
    for source in option._definition.sources(container):
        name = source.name
        if source.is_dangerous() and not source._definition.is_repeated:
            continue
        value = source()
        current_length = None if value is None else len(value)
        if length is False:
            length = current_length
            first = name
            option._definition.validate(option, length, why)
        elif length != current_length:
            if first is None:
                message = f"Lengths of {name} should be {length}"
            else:
                message = f"Lengths of {first} and {name} should not differ"
            issues.append(DataValidityError(message))
    return issues


class BaseGeneratedValueDefinition(RealItemDefinition):
    """Base class for all generated values. It just set
    that it is generated."""

    is_generated = True
    """ Generated value - the value is computed from other values """
    is_stored = False
    """ This property sets, that this Value/Option is generated. """
    is_validated = False
    """ By default, there is nothing to check on generated values """

    result_class = Option
    """ The generated Values creates :class:`Option` """

    _grammar = None
    """ Do not generated grammar, since this item is not readed, but computed from other values. """

    item_type = "generated value"

    def _save_to_file(
        self,
        file,
        value,
        always=False,
        name_in_grammar=None,
        delimiter="",
    ):
        """Generated values are runtime views and are never written."""
        return False

    def __repr__(self):
        return f"<{self.name} (generated)>"

    def _generic_info(self):
        return f"Calculated value {self.name}"

    def data_description(self, verbose: Union[bool, str, int] = False, show_hidden: bool = False, prefix: str = ""):
        return ""


class GeneratedValueDefinition(BaseGeneratedValueDefinition):
    """Definition of a value computed from its runtime section.

    ``getter`` receives ``(section)`` for ordinary access and
    ``(section, key)`` for indexed access. ``setter``, when supplied, receives
    ``(section, value)`` or ``(section, value, key)``. A setter that needs the
    active transaction can obtain it using
    :meth:`ConfigurationTransaction.current`.
    """

    @add_to_signature(RealItemDefinition.__init__, prepend=True)
    def __init__(
        self,
        name: str,
        getter: Callable[..., Any],
        setter: Optional[Callable[..., None]] = None,
        **kwargs: Any,
    ) -> None:
        """Define ``name`` using its runtime ``getter`` and optional ``setter``."""
        super().__init__(name, **kwargs)
        self.getter = getter
        self._setter = setter

    @property
    def setter(self):
        if not self._setter:
            raise ValueError(f"Setting the value(s) of {self.name} is not allowed")
        return self._setter

    def copy_value(self, value, all_values=False):
        return copy.deepcopy(value)


class Length(InheritingValueModifier):
    """Sometimes, the length of some array should appear in the config file"""

    is_generated = True
    is_validated = True
    is_stored = True

    validators = (_validate_length,)

    def __init__(self, *of, type=None, resizable=False):
        """Use an integer grammar type to constrain the generated count.

        A resizable length coordinates source arrays using their item_defaults.
        Assigning zero or None resets all sources to their declared defaults.
        """
        self.type = Integer(min=0) if type is None else type
        self.of = of
        self.resizable = resizable

    @property
    def _length(self):
        return next(modifier for modifier in self._modifiers if isinstance(modifier, Length))

    def sources(self, container):
        return (container[name] for name in self._length.of)

    @staticmethod
    def grow_related(source, transaction, size):
        """Validate length and grow peers in declaration order, before the edited source."""
        if source._container is not None:
            for option in source._container:
                definition = option._definition
                if not isinstance(definition, Length):
                    continue
                length = definition._length
                if (length.resizable and source.name in length.of and option.is_allowed()
                        and not definition._resize_sources(option, transaction, size, exclude=source)):
                    return False
        return True

    def stage_generated(self, option, transaction, value, key=_NO_KEY) -> bool:
        """Resize all sources atomically for an explicit length assignment."""
        with transaction.savepoint() as savepoint:
            changed = self._resize_sources(option, transaction, value)
            if not changed:
                savepoint.rollback()
            return changed

    def _resize_sources(self, option, transaction, value, *, exclude=None):
        """Validate the requested size and resize sources in the caller's savepoint."""
        length = self._length
        if not length.resizable:
            raise DataValidityError(
                f"{self.get_path()} is the length of {' and '.join(length.of)}: so it is generated automatically "
                "and can not be set."
            )
        try:
            if value is not None and value != 0:
                value = self.convert_and_validate(option, value)
        except DataValidityError as issue:
            transaction.validation.discard(issue)
            return False
        return all(source._resize(transaction, value, grow_only=exclude is not None)
                   for source in self.sources(option._container) if source is not exclude)

    def getter(self, container: Any, key: Any = None) -> Optional[int]:
        """Return the length of the first source value in ``container``."""
        val = next(self.sources(container))()
        if val is None:
            return None
        return len(val)

    def validate_parsed(self, option: Option) -> None:
        """Check whether ``option`` was present as required by parse conditions."""
        section = option._container
        parsed = section._parsed_values
        if parsed is None:
            return
        present = self.name in parsed or self.name in parsed.checks
        allowed = option.is_allowed()
        if present and not allowed:
            raise pp.ParseException(f"Option {self.get_path()} is not allowed for the current configuration")

    def _create_grammar(self, allow_dangerous, *, allow_incomplete=False):
        """Add check for the length"""

        def mark_for_validation(_s, _loc, tokens: Any) -> tuple:
            """Mark parsed length ``tokens`` for deferred validation."""
            return ValidateKey(tokens[0]), tokens[1]

        out = super()._create_grammar(allow_incomplete=allow_incomplete)
        return out.set_parse_action(mark_for_validation)


class NumpyViewDefinition(BaseGeneratedValueDefinition):
    """
    Values described by this description are possibly reshaped views into a large
    "raw data array"

    Parameters
    ----------
    name
      Name of the resulting variable

    data
      The source variable, from which the data are taken

    selector
      The selector, which select the data to be viewed. Any slice
      or simple numpy index is allowed.

    shape
      The data will be reshaped to given shape. The dimension can be given
      either by number, or by names of other container variables. E.g.
      ``('NE', 5)``

    transpose
     Transpose the source data before returning or indexing.
     If reorder is given, this settings has no effect.

    reorder
     Reorder the axes after reshaping. Argument is the array
     of axes order, e.g. (2,0,1) shifts the last axis to be the first.

    transform_key
     Transform function for the keys idnexing the array
     (e.g. the string name can be transformed to a propper numerical index)

    plot
     PlotInfo object that defines how the results are plotted
    """

    def data_description(self, verbose: Union[bool, str] = False, show_hidden=False, prefix: str = ""):
        if self.shape:
            shape = f"({self.shape})"
        else:
            shape = ""

        out = f"{prefix}{self.name} : view of {self.data}{shape}"
        return out

    @add_to_signature(RealItemDefinition.__init__, prepend=True)
    def __init__(
        self,
        name,
        data,
        selector=slice(None),
        shape=None,
        transpose=False,
        reorder=None,
        transform_key=None,
        *args,
        **kwargs,
    ):
        super().__init__(name, *args, **kwargs)
        self.selector = selector
        self.shape = shape
        self.data = data
        self.transform_key = transform_key
        if reorder:
            self.reorder = reorder
        else:
            self.reorder = transpose

    def determine_shape(self, container: Any) -> tuple:
        """Return the shape of the resulting array, possibly computed using
        properties of the other values in ``container``.

        """

        def get(i):
            if isinstance(i, str):
                return container[i]()
            return i

        return tuple([get(i) for i in self.shape])

    def source(self, container: Any) -> Any:
        """Return the selected source view in ``container``."""
        data = container[self.data]()
        if callable(self.selector):
            out = self.selector(data, container)
        else:
            out = data[self.selector]
        if self.shape:
            out = out.reshape(self.determine_shape(container))
        if self.reorder:
            out = np.transpose(out, axes=self.reorder if self.reorder is not True else None)
        return out

    def getter(self, container: Any, key: Any = None) -> Any:
        """Return the complete view or the item selected by ``key``."""
        out = self.source(container)
        if key is not None:
            if self.transform_key:
                key = self.transform_key(key, container)
            out = out[key]
        return out

    def setter(
        self,
        container: Any,
        value: Any,
        key: Any = slice(None),
    ) -> None:
        """Assign ``value`` at ``key`` in the mutable source view.

        Mutable view writes are deliberately immediate and cannot be rolled
        back.
        """
        if self.transform_key:
            key = self.transform_key(key, container)
        self.source(container)[key] = value

    def copy_value(self, value, all_values=False):
        return copy.copy(value)
