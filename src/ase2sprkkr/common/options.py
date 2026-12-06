"""The classes for storing one configuration value."""

from __future__ import annotations

import copy
from enum import Enum
import numpy as np
import pyparsing as pp
from typing import Any, Optional, Union
from collections.abc import Mapping

from ..common.grammar_types import mixed, Array
from .configuration import Configuration, UnknownMemberPolicy
from .native_preset_io import reading_preset
from ..common.misc import as_integer
from .dangerous_values import DangerousValue
from .configuration_transaction import ConfigurationTransaction
from .warnings import (
    DataValidityError,
    ValidationContext,
    ReportInvalidPolicy,
    RetainInvalidPolicy,
    ValidationResult,
)


class _OptionState(Enum):
    MISSING = 0


class _DiscardInvalidValue(Exception):
    """The proposed value was reported but must not be staged."""


class BaseOption(Configuration):
    """A base placeholder for a leaf element of a grammar file,
    both the a-value-holding ones (:class:`Option`) and
    dummy ones (Dummy)
    """

    def _save_to_file(self, file, always=False, name_in_grammar=None, delimiter=""):
        """Write the name-value pair to the given file, if the value
        is set."""
        return self._definition.output_definition._save_to_file(file, self, always, name_in_grammar, delimiter)

    def _find_members(self, name, is_option=None, lower_case=True):
        if self._definition.has_name(name, lower_case) and is_option is not False:
            yield self

    def get_path(self):
        return self._get_path()

    def _as_dict(self, get, *, explicit=False):
        return None

    def stage_clear(
        self,
        transaction: ConfigurationTransaction,
    ) -> bool:
        """Return false because a placeholder has no state to stage."""
        return False


class Dummy(BaseOption):
    def _validate(self, why: str) -> bool:
        """Accept validation phase ``why`` because a dummy has no value."""
        return True

    def has_any_value(self):
        return False

    def __repr__(self):
        return f"<DUMMY {self._definition.name}>"


class DummyStub(Dummy):
    def _as_dict(self, get, *, explicit=False):
        # Explicit state is exported by the real option, not its aliases.
        if explicit or not self.is_allowed():
            return None
        return get(self._container[self._definition.item])


class Option(BaseOption):
    """Class for one option (a configuration value) of SPRKKR - either to
    be used as a part of InputParameters or Potential configuration.
    Usage:

    >>> from ase2sprkkr.sprkkr.calculator import SPRKKR
    >>> calculator = SPRKKR()
    >>> conf = calculator.input_parameters
    >>> conf.ENERGY.ImE = 5.0
    >>> conf.ENERGY.ImE()
    unyt_quantity(5., 'Ry')
    >>> conf.ENERGY.ImE.info
    'Configuration value ImE'
    >>> conf.ENERGY.ImE.help()  # doctest: +ELLIPSIS, +NORMALIZE_WHITESPACE
    Configuration value ImE
    <BLANKLINE>
    ImE : Energy (<Real> [Ry|eV]) ≝ 0.0 Ry (optional)
    >>> conf.ENERGY.ImE.set_dangerous("1J")
    >>> conf.ENERGY.ImE()
    '1J'
    """

    _result = _OptionState.MISSING

    class Change:
        """Original state and finalization of a staged option value."""

        def __init__(self, option: "Option") -> None:
            """Capture the current state and hook of ``option``."""
            self.option = option
            self.hook = option._hook
            self.old_value = option._value
            self.old_result = option._result

        def commit(self) -> Any:
            if self.hook:
                return self.option, self.hook

        def rollback(self) -> None:
            self.option._value = self.old_value
            self.option._result = self.old_result

    class IndexedChange(Change):
        """Rollback state for an in-place indexed value change."""

        def __init__(self, option: "Option", key: Any) -> None:
            """Capture ``key`` and the surrounding state of ``option``."""
            super().__init__(option)
            self.key = key
            self.target = option(unpack=False, all_values=True)
            self.old_item = copy.deepcopy(self.target[key])

        def rollback(self) -> None:
            self.target[self.key] = self.old_item
            super().rollback()

    _NO_KEY = object()

    def __getattr__(self, name):
        try:
            definition = object.__getattribute__(self, "_definition")
        except AttributeError:
            raise AttributeError(name) from None

        index = definition.option_attribute_index(name)
        if index is None:
            raise AttributeError(
                f"{type(self).__name__!s} has no attribute {name!r}"
            )
        return self[index]

    def __setattr__(self, name, value):
        if not name.startswith("_"):
            try:
                definition = object.__getattribute__(self, "_definition")
            except AttributeError:
                pass
            else:
                index = definition.option_attribute_index(name)
                if index is not None:
                    self[index] = value
                    return
        object.__setattr__(self, name, value)

    def __init__(self, definition, container=None, value=None):
        """ "
        Parameters
        ----------
        definition: ValueDefinition
            The value type of the option and its format (in potential and/or task file)

        container:
            The container, that owns the object

        value: mixed
            The value of the option.
        """
        super().__init__(definition, container)
        self._hook = None
        self._definition.enrich(self)
        self._value = value

    def _value_or_default(self):
        d = self._definition
        if d.is_generated:
            return d.get_generated(self)
        if self._result is not _OptionState.MISSING:
            return self._result
        if self._value is not None:
            return self._value
        return d.normalize_default(self.default_value)

    def __call__(self, all_values: bool = False, unpack=True):
        """
        Return the value of the option.

        Parameters
        ----------
        all_values: Control the behavior for the dict_like repeated values
        (see `is_repeated` attribute of :class:`ConfigurationDefinition`).
        Pass True as this argument to obtain dictionary
        of all values. If False (the default) is given, only the 'wildcard' value
        (i.e. the one without array index, which is used for the all values not explicitly specified)
        is returned.
        """
        d = self._definition
        value = self._value_or_default()
        if d.is_repeated.is_dict and not all_values:
            value = DangerousValue.unwrap(value)
            value = value.get("def", self.default_value) if value is not None else self.default_value
            return DangerousValue.unwrap(value) if unpack else value
        return self._unpack_value(value) if unpack else value

    def is_dangerous(self):
        """Return, whether the option is set to a dangerous value, i.e. a value
        that bypass the validation."""
        return isinstance(self._value, DangerousValue)

    def set_dangerous(self, value, index=None):
        """Set the option to a dangerous value - i.e. to a value that bypass the
        type and value checks and enforcing.

        However, the type of such value is still checked by the proper mixed type.
        To completly bypass the check, set the value to an instance of DangerousValue
        class directly.
        """
        r = self._definition.is_repeated
        if index is None and r and (isinstance(value, Mapping) if r.is_dict else isinstance(value, (list, tuple, np.ndarray))):
            self.set(self._definition.dangerous_occurrences(value, validate=True))
            return
        value = self._create_dangerous_value(value)
        if index is not None:
            self[index] = value
        else:
            self.set(value)

    def _create_dangerous_value(self, value):
        return DangerousValue(value, self._definition.type_of_dangerous)

    @property
    def default_value(self):
        """Return default value for the option.
        The function is here, and not in the definition, since the default value can be given
        by callable, that accepts the Option as argument. This possibility is used in ase2sprkkr,
        when the default values of some options are generated from the underlined Atoms object
        """
        return self._definition.get_value(self)

    def set(
        self,
        value: Any,
        *,
        unknown: UnknownMemberPolicy = None,
        retain_invalid: Optional[RetainInvalidPolicy] = None,
        report_invalid: Optional[ReportInvalidPolicy] = None,
    ) -> None:
        """Set a value using independent retention and reporting policies.

        ``retain_invalid`` accepts ``"none"``, ``"typed"`` or ``"all"``.
        The latter stores unconvertible values as :class:`DangerousValue`.
        ``report_invalid`` accepts ``"raise"``, ``"warn"`` or ``"ignore"``.
        ``unknown`` is accepted for the common container/option assignment
        interface; leaf options do not perform member lookup.
        """
        with ConfigurationTransaction.use(
            self, retain_invalid=retain_invalid, report_invalid=report_invalid
        ) as transaction:
            if value is None and not self._definition.is_generated:
                self.stage_clear(transaction)
            else:
                self.stage(
                    transaction, value, unknown=unknown
                )

    def stage(
        self,
        transaction: ConfigurationTransaction,
        value: Any,
        *,
        unknown: UnknownMemberPolicy = None,
        key: Any = _NO_KEY,
        _source: str = "user",
    ) -> bool:
        """Stage ``value`` or indexed ``key`` in ``transaction``.

        Conversion and validation issues are recorded in the validation context owned by
        ``transaction``. ``unknown`` is accepted for compatibility with
        container staging.
        """
        validation = transaction.validation
        definition = self._definition
        repeated = definition.is_repeated
        parsed = _source == "parsed"

        def prepare(item: Any) -> Any:
            return self._prepare_occurrence(item, validation, parsed=parsed)

        try:
            if definition.is_generated:
                if key is self._NO_KEY:
                    definition.stage_generated(self, transaction, value)
                else:
                    definition.stage_generated(self, transaction, value, key)
                return True
            if key is not self._NO_KEY:
                if repeated.is_dict:
                    return self._stage_dictionary(transaction, {key: value}, self._dictionary_items())
                return self._stage_item(transaction, key, value)
            if _source == "stored":
                return self._stage_value(transaction, value)
            if value is None:
                converted = None
            elif repeated and isinstance(value, DangerousValue) and isinstance(
                value(), Mapping if repeated.is_dict else (list, tuple, np.ndarray)
            ):
                converted = definition.collect(definition.dangerous_occurrences(value(), value.value_type))
            elif repeated.is_dict:
                if isinstance(value, Mapping):
                    return self._stage_dictionary(transaction, value, parsed=parsed)
                return self._stage_dictionary(transaction, {"def": value}, self._dictionary_items(), parsed=parsed)
            elif repeated:
                if isinstance(value, Mapping):
                    raise ValueError('Mapping not allowed in Array-like repeated options')
                try:
                    value = (value,) if isinstance(value, (str, bytes)) else iter(value)
                except TypeError:
                    value = (value,)
                converted = definition.collect(prepare(item) for item in value)
            else:
                converted = prepare(value)
            return self._stage_value(transaction, converted)
        except _DiscardInvalidValue:
            return False

    def _dictionary_items(self):
        return DangerousValue.unwrap(self._value_or_default()) or {}

    def _stage_value(self, transaction, value):
        change = self.Change(self)
        self._value = value
        self.clear_result()
        transaction.push(change)
        return True

    def _stage_dictionary(self, transaction, entries, current=None, *, parsed=False):
        """Replace a dictionary or update only the supplied indices."""
        converted = {} if current is None else dict(current)
        rejected = False
        for key, value in entries.items():
            if current is not None and value is None:
                converted.pop(key, None)
                continue
            try:
                converted[key] = self._prepare_occurrence(value, transaction.validation, parsed=parsed)
            except _DiscardInvalidValue:
                rejected = True
        if rejected:
            return False
        d = self._definition
        return self._stage_value(transaction, d.collect(converted)
                                 if converted or current is None else None)

    def _stage_item(
        self, transaction: ConfigurationTransaction,
        key: Any,
        value: Any,
    ) -> bool:
        """Stage converted ``value`` at ``key`` in ``transaction``."""
        definition = self._definition
        validation = transaction.validation
        replace = not definition.is_repeated and definition.type.replace_index is not None
        converted = self._prepare_occurrence(
            value, validation,
            item=not replace and not definition.is_repeated and definition.type.array_access,
            key=key if replace else self._NO_KEY,
        )

        if replace:
            return self._stage_value(transaction, converted)

        current = self._value_or_default()
        if (definition.is_repeated.is_array and isinstance(key, (int, np.integer))
                and not isinstance(key, (bool, np.bool_)) and key >= 0):
            items = self._resize_items(transaction, current)
            if key >= len(items):
                from .generated_configuration_definitions import Length

                size = int(key) + 1
                with transaction.savepoint():
                    Length.grow_related(self, transaction, size)
                    self._resize(transaction, size, items, last=converted)
                return True
        if definition.is_repeated and (isinstance(current, DangerousValue) or isinstance(converted, DangerousValue)):
            items = list(DangerousValue.unwrap(current))
            for index in np.atleast_1d(np.arange(len(items))[key]).flat:
                items[index] = converted
            return self._stage_value(transaction, definition.collect(items))

        if self._value is None or self._result is not _OptionState.MISSING:
            target = copy.deepcopy(current)
            target[key] = converted
            return self._stage_value(transaction, target)

        change = self.IndexedChange(self, key)
        try:
            self._value[key] = converted
        except Exception:
            change.rollback()
            raise

        transaction.push(change)
        return True

    def _resize_items(self, transaction, current):
        """Return the canonical occurrences available for resizing."""
        if self._definition.is_repeated.is_dict or (
                isinstance(current, DangerousValue) and not self._definition.is_repeated.is_array):
            transaction.validation.discard(DataValidityError(f"Cannot resize {self._get_path()}: not a dense array value"))
            raise _DiscardInvalidValue
        current = DangerousValue.unwrap(current)
        return () if current is None else current

    def _resize(self, transaction, size, current, *, last=_NO_KEY):
        """Resize canonical occurrences to exactly size."""
        d = self._definition
        repeated = d.is_repeated.is_array
        validation = transaction.validation
        try:
            if len(current) == size:
                return
            items = list(current[:size])
            for _ in range(size - len(items) - (last is not self._NO_KEY)):
                default = d.item_default(self) if callable(d.item_default) else d.item_default
                if default is None:
                    raise ValueError(f"Cannot resize {self._get_path()}: missing items have no item_default")
                default = copy.deepcopy(default)
                if repeated:
                    default = self._prepare_occurrence(default, validation)
                elif isinstance(d.type, Array):
                    default = d.convert_value(self, default, item=True)
                    if d.type.is_numpy_array:
                        d.type.type.check_array_item(default)
                items.append(default)
            if last is not self._NO_KEY:
                items.append(last)
            value = d.collect(items) if repeated else self._prepare_occurrence(
                d.type.assemble(items), validation, parsed=True)
        except (DataValidityError, ValueError, TypeError, OverflowError) as issue:
            if not isinstance(issue, DataValidityError):
                issue = DataValidityError(str(issue), path=tuple(self._get_path().split(".")))
            validation.discard(issue)
            raise _DiscardInvalidValue from issue
        self._stage_value(transaction, value)

    def add_hook(self, hook):
        self._hook = hook

    def _check_array_access(self):
        """Check, whether the option is array type (or repeated) and thus it can be accessed as array using []"""
        return self._definition.check_array_acces(self)

    def _set_indexed_value(self, key, value):
        with ConfigurationTransaction.use(self) as transaction:
            self.stage(transaction, value, key=key)

    def __setitem__(self, name, value):
        """Set an item of a numbered array. If the Option is not a numbered array, throw an Exception."""
        d = self._definition
        if d.is_generated:
            return self._set_indexed_value(name, value)

        d.check_array_access()
        if not d.is_repeated.is_dict:
            return self._set_indexed_value(name, value)

        if isinstance(name, slice):
            start, step = name.start or 1, name.step or 1
            try:
                stop = name.stop or start + step * len(value)
                entries = zip(range(start, stop, step), value)
            except (TypeError, ValueError):
                if name.stop is None:
                    raise KeyError("To set a numbered array slice to one value, the slice end has to be specified")
                entries = ((key, value) for key in range(start, name.stop, step))
        else:
            entries = ((key, value) for key in (name if isinstance(name, (list, tuple)) else (name,)))

        updates = {}
        for key, item in entries:
            if not (d.is_repeated.is_numbered.has_default and key == "def"):
                try:
                    key = as_integer(key)
                except TypeError as exc:
                    raise KeyError("Numbered array indexes can be only integers, lists or slices") from exc
                if key < 1:
                    raise KeyError("Numbered array indexes has to be greater than zero")
            updates[key] = item
        with ConfigurationTransaction.use(self) as transaction:
            self._stage_dictionary(transaction, updates, self._dictionary_items())

    def __getitem__(self, name):
        """Get an item of a numbered array. If the Option is not a numbered array, throw an Exception."""
        d = self._definition
        if d.is_generated:
            return d.get_generated(self, name)
        d.check_array_access()
        if not d.is_repeated:
            return d.type.get_option_index(self, name)
        if not d.is_repeated.is_dict:
            return self()[name]

        if isinstance(name, (list, tuple)):
            return [self._getitem(n) for n in name]
        elif isinstance(name, slice):
            if name.stop is None:
                stop = max((i for i in self._dictionary_items() if i != "def"), default=1) + 1
                name = slice(max(1, name.start or 1), stop, name.step)
            return [self._getitem(n) for n in range(name.start, name.stop, name.step or 1)]
        return self._getitem(name)

    def _getitem(self, name):
        """Get a single item from a numbered array. For internal use - so no sanity checks"""
        if name != "def":
            try:
                name = as_integer(name)
            except TypeError as e:
                raise KeyError("Numbered array indexes can be only integers, lists or slices") from e
        values = self._dictionary_items()
        if name not in values:
            name = "def"
        return DangerousValue.unwrap(values[name]) if name in values else self.default_value

    def _unpack_value(self, value):
        if not isinstance(value, DangerousValue):
            return value
        value = value()
        r = self._definition.is_repeated
        return r.type.map(value, DangerousValue.unwrap) if r and value is not None else value

    def _pack_value(self, value):
        """Strictly convert and validate a single occurrence (e.g. a default)."""
        if isinstance(value, DangerousValue):
            return value
        return self._definition.convert_and_validate(self, value)

    def _prepare_occurrence(
        self,
        value: Any,
        validation: ValidationContext,
        *,
        item: bool = False,
        parsed: bool = False,
        key: Any = _NO_KEY,
    ) -> Any:
        """Normalize one occurrence and apply the transaction's validation rules."""
        if isinstance(value, DangerousValue) and key is self._NO_KEY:
            return value
        definition = self._definition
        try:
            converted = value if parsed else definition.convert_value(self, value, item=item, key=key)
        except DataValidityError as issue:
            if validation.retain_all and key is self._NO_KEY:
                validation.add(issue)
                return DangerousValue(value, definition.type_of_dangerous, validate=False)
            validation.discard(issue)
            raise _DiscardInvalidValue from issue

        issues = definition.validate_converted(self, converted, item=item)
        retain = validation.retain_typed or not any(
            isinstance(issue, DataValidityError) for issue in issues
        )
        record = validation.add if retain else validation.discard
        for issue in issues:
            record(issue)
        if not retain:
            raise _DiscardInvalidValue
        array_item = (definition.type.is_numpy_array if item and isinstance(definition.type, Array)
                      else not item and definition.is_repeated.type is definition.Repeated.Type.ARRAY)
        if array_item and (message := definition.validate_type(item).array_item_error(converted)):
            issue = DataValidityError(message)
            if item or not (validation.retain_all or validation.retain_typed and issues):
                validation.discard(issue)
                raise _DiscardInvalidValue
            if not issues:
                validation.add(issue)
            return DangerousValue(converted, definition.type if issues else definition.type_of_dangerous, False)
        return converted

    def __contains__(self, name):
        d = self._definition
        d.check_array_access()
        if not d.is_repeated.is_dict:
            return name in self()

        return self._value is not None and name in DangerousValue.unwrap(self._value)

    def get(self):
        """Return the value of self"""
        return self()

    @property
    def result(self):
        """Return the result value.

        In some cases, the value of an option have to be translated for the output.
        E.g. the site can be given as site object, but the integer index is
        required in the output.

        In a such case, this property can be utilized: the value of the option is
        retained as is and the transformed value is stored in the result.
        """
        if self._result is not _OptionState.MISSING:
            if isinstance(self._result, DangerousValue):
                return self._result.value
            return self._result
        return self(all_values=True)

    @result.setter
    def result(self, value):
        self._result = value

    def clear_result(self):
        self._result = _OptionState.MISSING

    def stage_clear(
        self,
        transaction: ConfigurationTransaction,
    ) -> bool:
        """Stage clearing in ``transaction`` without global validation."""
        if self._definition.is_generated:
            return self.stage(transaction, None)
        if not self._definition.type.has_value:
            return False
        return self.stage(transaction, None)

    def is_changed(self) -> bool:
        """True, if the value is set and the value differs from the default"""
        return self.value_and_changed()[1]

    def is_set(self) -> bool:
        """True, if the value is set (even equal to the default value)"""
        return self._value is not None

    def _written_value(self, always=False):
        """
        Parameters
        ----------
        always:
          Skip all condition checking

        Returns
        -------
        write value: Any
          The value to be written
        write: bool,
          Whether to write the value or not
        """
        d = self._definition
        if not d.is_stored:
            return None, False

        if not always:
            if not self.is_allowed():
                return None, False
        if not d.write_condition(self):
            return None, False

        if not d.type.has_value:
            return None, True

        if self.is_dangerous():
            return self._value, self._value() is not None

        value = self.result
        missing, _, np = d.type.missing_value()
        if np.__class__ is value.__class__ and np == value:
            return value, False
        if value is None or (not d.is_always_added and self.is_it_the_default_value(value)):
            return value, False
        return value, True

    def is_required(self) -> Union[bool, str]:
        """Return requiredness for this option."""
        r = self._definition.is_required
        if not r:
            return False
        if callable(r):
            return r(self)
        return r

    def _validate(self, why: str) -> None:
        """Validate this option for phase ``why``."""
        d = self._definition

        if why == "parse":
            parsed = ConfigurationTransaction.parsed_values(self._container)
            if d.validate_parsed:
                d.validate_parsed(self, parsed)
            if (
                parsed is not None
                and d.is_stored
                and self.is_allowed()
                and not d.is_optional_for(self)
                and self.name not in parsed
                and self.name not in parsed.checks
            ):
                # Conditions and callable optionality are resolved here, once
                # all sections have been staged. Absence is a parse error,
                # unlike semantic validation of an explicitly supplied value.
                message = f"Missing non-optional input item {self._get_path()}"
                if not parsed.allow_incomplete:
                    raise pp.ParseException(message)
                # The grammar already reported unconditional omissions.
                # Runtime-dependent presence is resolved only at this stage.
                if (d.condition is not None or callable(d.is_optional)) and not reading_preset():
                    DataValidityError.warn(message)
        if not self.is_allowed():
            return

        if (why in ("setup", "save") and not d.is_generated and d.type.has_value
                and (d.is_validated is None or d.is_validated)):
            value = self(unpack=False, all_values=True)
            if d.is_repeated and value is not None:
                value = DangerousValue.unwrap(value)
                items = value.values() if d.is_repeated.is_dict else value
            else:
                items = (value,)
            for item in items:
                if not isinstance(item, DangerousValue):
                    d.validate(self, item, why)
            if d.is_repeated and value is not None:
                ValidationResult.emit(d.repeated_count.validate(self, len(value), why))

        d.run_validators(self, why)

    @property
    def name(self):
        return self._definition.name

    def _as_dict(self, get, *, explicit=False):
        if not explicit and not self.is_allowed():
            return None
        return get(self)

    def value_and_changed(self):
        """Return value and whether the value was changed

        Returns
        -------
        value:mixed
          The value of the options (return all values for 'numbered array')

        changed:bool
          Whether the value is the same as the default value or not
        """
        d = self._definition
        if d.is_generated:
            return self(), False

        value = self._unpack_value(self._value)
        if value is not None:
            return value, self.is_dangerous() or not self.is_it_the_default_value(value)
        return d.normalize_default(self.default_value), False

    def is_it_the_default_value(self, value):
        """Return, whether the given value is the default value. For
        numbered array, only the wildcard value can be set and this value
        have to be the same as the default."""
        d = self._definition
        if d.is_generated:
            return True

        default = self.default_value
        if d.is_repeated and value is not None:
            if default is None or len(value) != 1:
                return False
            if d.is_repeated.is_dict and "def" not in value:
                return False
            value = value["def" if d.is_repeated.is_dict else 0]
        return d.type.is_the_same_value(value, default)

    def has_any_value(self):
        return self.result is not None

    def __len__(self):
        return len(self())

    def __iter__(self):
        return iter(self())

    def __bool__(self):
        return True

    def __repr__(self):
        if self._definition.is_generated:
            return f"<Generated value {self._get_path()}>"
        else:
            v = self._value
            o = None

        if o is None and v is None:
            v = self.default_value
            if callable(v):
                v = "fn()"
            if v is not None:
                o = " (default)"

        if v is None:
            if o:
                o = "out" + o
            else:
                o = "out"
            v = ""
        else:
            o = ""
            v = " = " + str(v)
            if len(v) > 20:
                v = f"{v[:10]}...{v[-10:]}"

        type = "(generated)" if self._definition.is_generated else f"of type {self._definition.type}"
        return f"<Option {self._get_path()} {type} with{o} value{v}>"


class CustomOption(Option):
    """An user-added option (configuration value). It can be removed from the section."""

    def remove(self):
        """Remove me from my "parent" section"""
        self._container.remove_member(self._definition.name)

    @classmethod
    def factory(cls, value_definition, type=mixed):
        """Returns factory function for the given value definition"""

        def create(name, section):
            definition = value_definition(name, type)
            definition.removable = True
            return cls(definition, section)

        create.grammar_type = type
        return create
