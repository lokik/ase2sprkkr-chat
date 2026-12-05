"""
Configuration definitions are classes, that desribes
the syntax of a configuration file, or its parts
(sections or configuration options)

They are able both to parse a file, which results in an
instance of (an instance of :py:class:`ase2sprkkr.common.Configuration`,
e.g. an :py:class:`Option<ase2sprkkr.common.options.Option>` or
:py:class:`Section<ase2sprkkr.common.configuration_containers.Section>`
), or write such object to a file.
"""

import pyparsing as pp
from enum import Enum
import inspect
from typing import Callable, Dict, Iterable, Optional, Union, Any
import itertools
from threading import RLock
from . import backward_compatibility  # NOQA
import re

from .options import Dummy, parsed_option_value
from .decorators import cached_class_property, cached_property
from .grammar import as_delimiter, Suppress, TokenConverter, GrammarPool
from .parsing_results import Key, dict_from_parsed
from .grammar_types.basic import Separator, KeywordSeparator
from .repetition import Repeated, RepeatedItemGrammar
from .warnings import DataValidityError, DataValidityWarning, ValidationResult


Validator = Callable[[Any, str], Any]
_NO_GENERATED_KEY = object()
_definition_lock = RLock()


class _TreeState(Enum):
    UNFINALIZED = 0
    FINALIZING = 1
    FINALIZED = 2


def _definition_write_condition_always_true(_):
    return True


def _validate_warning_condition(item: Any, _why: str) -> Any:
    """Run the legacy one-value warning condition as an ordinary validator."""
    condition = item._definition.warning_condition
    if condition is None:
        return None
    value = item() if item._definition.is_option else item
    result = condition(value)
    if result is None or isinstance(result, ValidationResult):
        return result
    return DataValidityWarning(result)


class NotAllowed:
    """Object of this class can be returned as a result of a :func:ConfigurationDefinition.condition"""

    def __init__(self, msg):
        self.msg = msg

    def __str__(self):
        return self.msg

    def __bool__(self):
        """When returned, the value is NOT ALLOWED"""
        return False


class BaseDefinition:
    """This class is a member of definition of configuration, that can be both
    real (holds a value or values) or just virtual.
    Virtual definitions do not store values, generates grammar e.g. using other members
    of the container etc...

    Parameters
    ----------
    name: str
        Name of the value/section

    is_optional: bool or callable
        Whether this element may be omitted from a parsed file. A callable
        accepts the runtime item and is evaluated after parsing.

    condition
       Optional runtime predicate ``condition(item)``. Its result is returned by
       ``item.is_allowed()`` when the item belongs to the selected structure.
    """

    validate_parsed = None
    """Can be redefined for checks that require knowing which input items were explicitly parsed."""

    Repeated = Repeated
    """Supported repetition modes; retained here as part of the public definition API."""

    is_option = True
    """Whether this definition creates a leaf option rather than a container."""

    is_generated = False
    """Whether the runtime option computes its value from other values."""

    is_stored = False
    """Whether this definition has an explicit representation in input files.
    Virtual definitions and non-stored generated values are not stored.
    """

    #
    #
    def _resolve_is_optional(self, is_optional):
        """Resolve an unspecified grammar-optional flag for this definition."""
        return False if is_optional is None else is_optional

    def __init__(self, name, is_optional=None, condition=None):
        self.name = name
        self.name_lcase = name.lower()
        self.is_optional = self._resolve_is_optional(is_optional)
        self.condition = condition
        self.grammar_hooks = []
        self.container = None
        self._tree_state = _TreeState.UNFINALIZED

    def __getstate__(self):
        """Exclude compiled pyparsing grammars from serialized definitions.

        Grammars contain local parse-action closures that cannot be pickled.
        They are derived from the definition and rebuilt lazily after loading.
        """
        state = self.__dict__.copy()
        state.pop("_grammar_cache", None)
        return state

    removable = False
    """Only custom definitions created for a runtime container are removable."""

    is_repeated = Repeated.NO
    """ By default, the configuration items are not repeated """

    _structural_owner = None

    def append_grammar(self, parts, occurrence, allow_incomplete):
        grammar = occurrence(self)
        if grammar is not None:
            parts.append(grammar)

    def structural_values(self, container):
        if self.create_object:
            yield container[self.name]

    @property
    def runtime_names(self):
        return self.all_names

    def interactive_names(self):
        for i in self.runtime_names:
            yield re.sub(r"[()]", "", re.sub(r"[-\s.]", "_", i))

    @property
    def all_names(self):
        yield self.name

    def has_name(self, name, lower_case=False):
        return name == (self.name_lcase if lower_case else self.name)

    def is_optional_for(self, item):
        """Evaluate whether the runtime item may be omitted from input."""
        optional = self.is_optional
        return bool(optional(item)) if callable(optional) else bool(optional)

    @property
    def has_deferred_presence(self):
        """Whether required presence depends on the staged runtime configuration."""
        return (self.condition is not None or self._structural_owner is not None
                or callable(self.is_optional))

    def clear_grammar_cache(self):
        """Invalidate compiled grammars for this node, its subtree and ancestors.

        Call this after changing grammar parameters of an already-used schema.
        It does not rebind structural relationships. Build an independent schema
        with copy() to change a finalized Switch layout.
        Hook registration handles invalidation automatically.
        """
        def clear_subtree(definition):
            definition.__dict__.pop("_grammar_cache", None)
            if not definition.is_option:
                for member in definition.members():
                    clear_subtree(member)

        clear_subtree(self)
        parent = self.container
        while parent is not None:
            parent.__dict__.pop("_grammar_cache", None)
            parent = parent.container

    def add_grammar_hook(self, hook):
        """Register a grammar hook and invalidate affected compiled grammars."""
        self.grammar_hooks.append(hook)
        self.clear_grammar_cache()

    def remove_grammar_hook(self, hook):
        """Remove a grammar hook and invalidate affected compiled grammars."""
        self.grammar_hooks.remove(hook)
        self.clear_grammar_cache()

    def grammar(self, allow_dangerous: bool = False, *, allow_incomplete: bool = False):
        """Return a pool of compiled parsers for the requested parse policy.

        Each concurrent parse borrows its own grammar. Changes to grammar
        parameters require :meth:`clear_grammar_cache`; finalized control
        layouts require a fresh definition.
        """
        self._finalize()
        key = (allow_dangerous, allow_incomplete)
        with _definition_lock:
            cache = self.__dict__.setdefault("_grammar_cache", {})
            if key not in cache:
                builder = self._grammar
                if builder is None:
                    cache[key] = None
                else:
                    cache[key] = GrammarPool(
                        lambda: builder(allow_dangerous, allow_incomplete=allow_incomplete)
                    )
            return cache[key]

    def _get_root_definition(self):
        """Return the root of the definition tree containing this item."""
        root = self
        while root.container is not None:
            root = root.container
        return root

    def _finalize(self):
        """Finalize the complete definition tree before its first use."""
        root = self._get_root_definition()
        if root._tree_state is _TreeState.FINALIZED:
            return
        with _definition_lock:
            if root._tree_state is not _TreeState.UNFINALIZED:
                return
            root._tree_state = _TreeState.FINALIZING
            try:
                root.added_to_container(None)
            except Exception:
                root._tree_state = _TreeState.UNFINALIZED
                raise
            else:
                root._tree_state = _TreeState.FINALIZED

    @property
    def _grammar(self):
        """Return the grammar. Descendants can redefine this method e.g. to allow
        not to generate the grammar at all.
        This method is implemented by property, that conditionaly returns the
        real method.

        Returns
           func: callable
           Function to generate grammar or None if no grammar is returned
        """
        return self._hooked_grammar

    def has_grammar(self):
        """Returns, whether the definition generates a grammar or not. By default,
        it just check the self._grammar"""
        return self._grammar

    def _hooked_grammar(self, allow_dangerous: bool = False, **kwargs):
        """Generates grammar. Unlike :meth:`grammar`, it does not change the
        global pyparsing state to ensure that the generated grammar will handle
        whitespaces in a propper way. Unlike the :meth:`_create_grammar` method,
        which should contain implementation of the grammar creation, this function
        add the common functionality to the generated grammar (currently,
        just the grammar hooks)
        """
        out = self._create_grammar(allow_dangerous, **kwargs)
        return self._add_hooks_to_grammar(out)

    def _add_hooks_to_grammar(self, grammar):
        """Add registered grammar hooks to a grammar.

        Developer note: the hooks are added even by grammar types, so it
        can not accept definition as argument, if you need it, use the closure
        of the hook to "pass" the argument.
        """
        if self.grammar_hooks:
            for i in self.grammar_hooks:
                hooked = i(grammar)
                if hooked is not None:
                    grammar = hooked
        return grammar

    def added_to_container(self, container):
        """Hook called, when the object is assigned to the container (currently from the container
        constructor)"""
        self.container = container

    def get_path(self):
        out = self.name
        if self.container and self.container.container:
            return self.container.get_path() + "." + out
        return out

    def info(self, *args, **kwargs):
        return "This object is not intended for a direct use."

    def description(self, *args, **kwargs):
        return "This object is not intended for a direct use."

    def _get_init_args_mapping_for_copy(self) -> Dict[str, str]:
        """
        Compute the dictionary that defines the attributes to create a copy of this object
        using the constructor.

        Returns
        -------
        copy: Dict
           The returning dictionary has this structure:
           { name of the argument of the __init__ function : name of the object attribute }
        """

        if "_copy_args" not in self.__class__.__dict__:
            args = inspect.getfullargspec(self.__class__.__init__).args[1:]
            self.__class__._copy_args = {
                value: "_" + value if "_" + value in self.__dict__ else value
                for value in args
                if value not in self._copy_excluded_args
            }
        return self.__class__._copy_args

    def _get_init_args_for_copy(self, **kwargs) -> Dict[str, Any]:
        """Compute the dictionary-kwargs to create copy"""
        out = {k: getattr(self, v) for k, v in self._get_init_args_mapping_for_copy().items()}
        out.update(kwargs)
        return out

    def copy(self, **kwargs):
        arguments = self._get_init_args_for_copy(**kwargs)
        return self.__class__(**arguments)

    def create_object(self, container=None):
        """Creates Section/Option/.... object (whose properties I define)"""
        self._finalize()
        return self.result_class(self, container)

    is_independent_on_the_predecessor = True

    _copy_excluded_args = ["container", "grammar_hooks"]

    def enrich(self, option):
        return option

    @property
    def output_definition(self):
        return self.__dict__.get("_output_definition", self)

    @output_definition.setter
    def output_definition(self, od):
        """Set a special object for writing"""
        self.__dict__["_output_definition"] = od

    def accept_value(self, value) -> bool:
        """
        Return, whether a given value is accepted by this type of object.
        Accepting does not mean that the value can be validated. It is a
        base check, that a type of the value is suitable to be used here.
        If it is not -- e.g. single value is assigned to a section -- then
        the container can try to find another object (e.g. contained value
        of the same name) where the value is accepted.
        """
        return True


class RealItemDefinition(BaseDefinition):
    """A base class for a configuration definition, either of an option, or of a container.
    The definition determine the type of value(s) in the configuration/problem-definition file,
    the format of the values, the way how it/they is/are read etc...
    """

    result_class = None
    """ Parsing of the data results in an instance of this class. To be redefined in descendants. """

    is_stored = True
    """Real values and containers are present in input files by default."""

    name_in_grammar = True
    """ Is the name of the value/section present in the file?

   When False, the option/section name is not written to the file at all. The value(s)
   of the option/section is/are then expected to be located in the file
   just after the previous one.

   By default, all options and sections… are named (in the configuration file). However,
   the attribute can be redefined in instantiated objects and/or descendant classes to change
   the behavior.
   """
    info_in_data_description = False

    def __init__(
        self,
        name,
        written_name=None,
        is_optional=None,
        is_hidden=False,
        is_expert=False,
        experimental=False,
        name_in_grammar=None,
        name_format=None,
        info=None,
        description=None,
        name_regex=None,
        condition=None,
        write_condition=None,
        result_class=None,
        is_repeated=False,
        repeated_delimiter=None,
        repeated_count=None,
        repeated_with_name=None,
        warning_condition: Optional[Callable[[Any], Any]] = None,
        validators: Optional[Union[Validator, Iterable[Validator]]] = (),
        plot=None,
        indent=None
    ):
        """
        Parameters
        ----------
         name: str | Tuple(str)
           Name of the value/section

         written_name: str or None
           Name to write to the input file. Default None means use the name.

         is_optional: bool or callable
           If True, the section/value may be omitted from input. A callable
           accepts its runtime item and is evaluated after parsing.

         is_hidden: boolean
           Hidden values are not offered to a user, usually they are
           set by another object (and so a direct setting of their values
           has no sense)

         is_expert: boolean
           Expert values/sections are not required and they are somewhat hidden
           from the user

         experimental: bool
           Whether this value or section is experimental (metadata only).

         name_in_grammar: boolean or None
           If False, there the name of the variable is not printed in the
           configuration file. The variable is recognized by its position.
           If None, the default class value is used

         name_format: str or None
           The way how the name is written

         info: str
           A short help message for the value/section. It will be the perex for description.

         description: str
            The additional informations for the users.

         write_condition
            If defined, write the value, only if write_condition(the option) is True.

         condition
            Optional semantic predicate ``condition(item)``.

         result_class
            Redefine the class that holds data for this option/section.

         is_repeated: bool or string
          The section can be repeated.
          If a non-empty string is given, the values are divided by the string.

         repeated_delimiter: string
            The delimiter used between repeated instances of self, if not repeated_with_name

         repeated_count: string or int or tuple or callable
            The number of repetitions, or a (minimum, maximum) tuple. If string, the repetition is given from the parsed value at that exact
            path; ``..`` selects the parent section (for example ``..NPAN``). If callable, the function is called
            on the values of the local options named by its parameters.

         repeated_with_name: bool
            If True, the whole value-name pair is repeated

         warning_condition
            A one-value warning condition executed through the validator
            pipeline.

         validators
            A callable or an iterable of callables accepting the runtime item
            and the validation reason (``set``, ``parse``, ``setup`` or ``save``). Validators return a
            :class:`DataValidityWarning`, :class:`DataValidityError`, an
            iterable of such issues, or None.

          indent
            Vytiskne daný string před názvem
        """
        if isinstance(name, (tuple, list)):
            self._aliases = tuple(name[1:])
            name = name[0]
        else:
            self._aliases = ()
        super().__init__(name, is_optional, condition)
        self.written_name = written_name or self.name


        """ The name of the option/section """
        self.name_regex = name_regex
        self.is_expert = is_expert
        self.experimental = experimental
        self.is_hidden = is_hidden
        self.write_condition = write_condition or _definition_write_condition_always_true
        if name_in_grammar is not None:
            self.__dict__['name_in_grammar'] = name_in_grammar
        self._info = info
        """ A short help text describing the content for the users. """
        self._description = description
        """ A longer help text describing the content for the users. """
        if result_class:
            self.result_class = result_class
        self.warning_condition = warning_condition
        if validators is None:
            self.validators = ()
        elif callable(validators):
            self.validators = (validators,)
        else:
            self.validators = tuple(validators)
            if not all(callable(validator) for validator in self.validators):
                raise TypeError("validators must be callable")
        if indent:
            if name_format is not None:
                raise ValueError("You can not specify both name_format and indent")
            name_format= indent + "{}"
        self.name_format = name_format
        self.plot = plot

        self.is_repeated = self.Repeated.create(is_repeated, self.default_repeated_type)
        if self.is_repeated.is_numbered and repeated_with_name and not self.name_in_grammar:
            raise ValueError("Repeated numbered items have to have its name in the grammar")
        self._repeated_delimiter = (
            as_delimiter(repeated_delimiter) if repeated_delimiter is not None else None
        )
        self.repeated_count = RepeatedItemGrammar.create(is_repeated, repeated_count)
        self.repeated_with_name = repeated_with_name

    default_repeated_type = Repeated.REPEATED

    all_names = None  # remove the property

    @property
    def repeated_delimiter(self):
        if self._repeated_delimiter is not None:
            return self._repeated_delimiter
        if self.repeated_with_name and self.container:
            return self.container.delimiter
        return pp.Empty().set_name("")

    def added_to_container(self, container):
        """Hook called when this item is assigned to a parent container.

        Used to attach grammar hooks for dynamic repeated-count behavior.
        """
        self.repeated_count.apply_hooks(container)
        super().added_to_container(container)
        self.__dict__.pop("runtime_names", None)
        self.__dict__.pop("lower_case_names", None)

    @property
    def all_names(self):
        """Internal identity, declared aliases, and the native name."""
        names = (self.name, *self._aliases)
        return names if self.written_name in names else (*names, self.written_name)

    @cached_property
    def runtime_names(self):
        # Preserve declared names for native grammar and schema copies.
        written = self.written_name
        if (written != self.name and self.container is not None
                and any(other is not self
                        and (self._structural_owner is not None or other._structural_owner is not None)
                        and written.lower() in (name.lower() for name in other.all_names)
                        for other in self.container.members())):
            return tuple(name for name in self.all_names if name != written)
        return tuple(self.all_names)

    @cached_property
    def lower_case_names(self):
        return [i.lower() for i in self.runtime_names]

    def enrich(self, option):
        if self.plot:
            if not isinstance(self.plot, tuple):
                plot = (self.plot, lambda self,**kwargs: 1)
            else:
                plot = self.plot
            option.plot = lambda **kwargs: plot[0](option, **kwargs)
            option.number_of_plots = lambda **kwargs: plot[1](option, **kwargs)
            option.plot.__doc__ = " Plot the data."
            option.number_of_plots.__doc__ = " Return the number of plots to draw."

    def option_attribute_index(self, name):
        """Return an index exposed as ``option.<name>``, or ``None``."""
        return None

    @property
    def formated_name(self):
        name = self.written_name
        if self.name_format:
            return self.name_format.format(name)
        return name

    def has_name(self, name, lower_case=False):
        return name in (self.lower_case_names if lower_case else self.runtime_names)

    def run_validators(self, item: Any, why: str) -> None:
        """Run validators for runtime ``item`` during ``why``."""
        for validator in itertools.chain(self.intrinsic_validators, self.validators):
            ValidationResult.emit(validator(item, why))

    def get_generated(self, option: Any, key: Any = _NO_GENERATED_KEY) -> Any:
        """Invoke a generated getter using its section-oriented API."""
        if key is _NO_GENERATED_KEY:
            return self.getter(option._container)
        return self.getter(option._container, key)

    def stage_generated(
        self,
        option: Any,
        transaction: Any,
        value: Any,
        key: Any = _NO_GENERATED_KEY,
    ) -> None:
        """Invoke a generated setter using its section-oriented API."""
        if key is _NO_GENERATED_KEY:
            self.setter(option._container, value)
        else:
            self.setter(option._container, value, key)

    intrinsic_validators = (_validate_warning_condition,)

    def all_names_in_grammar(self):
        if not self.name_in_grammar:
            return
        yield from self.all_names

    def allow_duplication(self):
        """Can be the item repeated in the output file"""
        return False

    @property
    def is_independent_on_the_predecessor(self):
        """Some value have to be positioned just after their predecessor
        in the output.
        """
        return self.name_in_grammar

    def info(self, generic: bool = True) -> str:
        """Return short help string.

        Parameters
        ----------
        generic
          If the definition has no help specified and generic is True, return a (not saying much) generic help string
        """
        out = self._info
        if not out:
            if generic:
                out = self._generic_info()
            else:
                out = ""
        return out

    _description_indentation = "    "
    """ Nested levels of description will be indented using this 'prefix' """

    def description(self, verbose: bool = True, show_hidden=False, prefix: str = ""):
        """
        Parameters
        ----------
        verbose: bool
          If true, add also detailed documentation of all included items (e.g. members of a container)

        show_hidden: bool
          If ``False`` (default), do not show descriptions of hidden members.

        prefix
          The string, with with each line will begin (commonly the spaces for the indentation).
        """
        out = [prefix + self.info().replace("\n", "\n" + prefix), prefix]

        # out.append(f"{prefix}Data description\n"
        #            f"{prefix}----------------")

        out.append(self.data_description(verbose, show_hidden, prefix))
        if self._description:
            out.append("\n")
            out.append(prefix + self._description.replace("\n", "\n" + prefix))
        return "\n".join(out)

    def _grammar_of_name(self):
        """
        Return grammar for the name (and possible alternative names etc.)
        """
        numbering = self.is_repeated.grammar_numbering
        if self.name_regex:
            reg = pp.Regex(self.name_regex)
            if self.do_not_skip_whitespaces_before_name:
                reg.leave_whitespace()
            names = [pp.Regex(self.name_regex)]
        else:
            names = self.all_names_in_grammar()
            keyword = pp.CaselessLiteral if numbering else pp.CaselessKeyword
            if self.do_not_skip_whitespaces_before_name:
                names = [keyword(i).leave_whitespace() for i in names]
            else:
                names = [keyword(i) for i in names]
        if len(names) > 1:
            name = pp.Or(names)
            if self.do_not_skip_whitespaces_before_name:
                name = name.leave_whitespace()
        else:
            name = names[0]
        if self.is_repeated:
            if numbering:
                idx = pp.Word(pp.nums)
                if numbering.has_default:
                    name += pp.Optional(idx, default="def")
                else:
                    name += idx
                name += pp.WordEnd(pp.alphanums + "_")
        name.set_parse_action(lambda _s, _loc, x: self.is_repeated.key_type(self.name, *x.asList()[1:]))
        return name

    def _tuple_with_my_name(self, expr, delimiter=None, has_value: bool = True, name_in_grammar=None):
        """Create the grammar returning tuple (self.name, <result of the expr>)

        Parameters
        ----------
        expr
          Pyparsing expresion for the value of the option/section
        delimiter
          Pyparsing expression for the name-value delimiter
        has_value
          If False, do not add the parsed value to the results.
          This can be used e.g. for separators (see :class:`ase2sprkkr.common.grammar_types.Separator`) etc.
        """
        from ase2sprkkr.common.value_definitions import ValueDefinition
        if self.name_in_grammar if name_in_grammar is None else name_in_grammar:
            name = self._grammar_of_name()
            if delimiter:
                name += delimiter
            name.suppress()
            out = name - expr
            if has_value:
                out.add_parse_action(lambda _s, _loc, x: tuple(x) )
            else:
                out = Suppress(out)
        else:
            if has_value:
                out = TokenConverter(expr)

                def tupled(_s, _loc, x):
                    v = x[0]
                    if isinstance(v, pp.ParseResults):
                        v = v.asList()
                    return (self.is_repeated.key_type(self.name), v)

                out.add_parse_action(tupled)
            else:
                out = Suppress(out)
        return out

    do_not_skip_whitespaces_before_name = False

    def _get_init_args_for_copy(self, **kwargs):
        out = super()._get_init_args_for_copy(**kwargs)
        if self._aliases and "name" in out and "name" not in kwargs:
            out["name"] = (self.name, *self._aliases)
        return out

    _copy_excluded_args = BaseDefinition._copy_excluded_args + ["expert", "indent"]


class VirtualDefinition(BaseDefinition):
    """Base class for a definition, that do not have value, just control
    the flow of the parsing"""

    is_hidden = True
    counter = 1
    item_type = "control item"

    def create_object(self, container=None):
        return Dummy(self, container)

    def __init__(self, name=None, template=None, is_optional=False, condition=None):
        if not name:
            if not template:
                template = self.__class__.__name__.upper()
            name = f"_{template}_{VirtualDefinition.counter}"
            VirtualDefinition.counter += 1
        super().__init__(name, is_optional, condition)

    def all_names_in_grammar(self):
        return iter(())


class ControlDefinition(VirtualDefinition):
    """Structural control nodes have no independent runtime value."""

    create_object = None
    _grammar = None

    def member_names(self):
        """Names of definitions controlled by this structure."""
        raise NotImplementedError

    def bind_members(self, container):
        """Bind the controlled members before attaching the definitions."""
        raise NotImplementedError


class Ignored:
    """Output definition for an ignored option.
    Output definition can override the standard definition and
    set a special way how the item is read/writen:
    such option is not readed/writed at all... or is readed/writed
    by an another option, see :meth:`gather`
    """

    @cached_class_property
    def singleton(cls):
        return cls()

    _grammar = None

    def has_grammar(self):
        return False

    def _save_to_file(self, file, value, name_in_grammar=None, delimiter=""):
        return False


class Gather:
    """
    Output definition for the element of grammar, that reads besides himself
    other grammar elements, such that their names goes first and then the
    values go. See gather."""

    def __init__(self, *items, name_delimiter=" ", value_delimiter="\t", value_delimiter_grammar=""):
        if len(items) == 0:
            raise ValueError("Gather requires at least one value")
        self.items = items
        self.name_delimiter = name_delimiter
        self.value_delimiter = value_delimiter
        self.value_delimiter_grammar = value_delimiter_grammar

    def bind(self):
        self.items[0].output_definition = self
        for item in self.items[1:]:
            item.output_definition = Ignored.singleton
        return self.items

    def copy_for(self, members):
        group = Gather(*(members[item.name] for item in self.items),
                       name_delimiter=self.name_delimiter,
                       value_delimiter=self.value_delimiter,
                       value_delimiter_grammar=self.value_delimiter_grammar)
        group.bind()

    def _grammar(self, allow_dangerous=False, *, allow_incomplete=False, **kwargs):
        names = [i._grammar_of_name() for i in self.items if i.name_in_grammar]
        ln = len(names)
        delimiter = bool(names)

        def values():
            nonlocal delimiter
            for i in self.items:
                yield i._grammar(
                    allow_dangerous, allow_incomplete=allow_incomplete,
                    name_value_delimiter=delimiter, name_in_grammar=False, original=True,
                )
                delimiter = self.value_delimiter_grammar

        names.extend(values())
        out = pp.And(names)

        def discard_names(_s, _loc, x):
            x = x.asList()
            return x[ln:]

        out.set_parse_action(discard_names)
        return out

    def _save_to_file(self, file, value, name_in_grammar=None, delimiter=""):
        if name_in_grammar is not False:
            names = self.name_delimiter.join(i.formated_name for i in self.items if i.name_in_grammar)
        else:
            names = None
        if names:
            value._definition.write_name(file, names, delimiter)
            delimiter = str(self.items[0].delimiter)
        else:
            delimiter = ""

        def write(i):
            val, write = i._written_value()
            if write:
                if not i._definition.write_value(file, i, val, delimiter):
                    raise NotImplementedError("Gathered values have to be always written")
            else:
                raise NotImplementedError("Gathered values have to be always written")

        write(value)
        delimiter = self.value_delimiter
        for i in self.items[1:]:
            write(value._container[i.name])
        return True


def gather(first, *members):
    """Modify the given option definitions, that they appears
    in the output file in the form::

        <NAME> <NAME 2> <NAME 3> ... = <VALUE 1> <VALUE 2> <VALUE 3> ...
    """
    return Gather(first, *members).bind()


def _identity(value):
    return value


def switch(item, values, condition=_identity, name=None):
    """Declare one definition per identity and ordered branches referencing them."""
    definitions = {}
    branches = {}
    for key, branch in values.items():
        if isinstance(branch, str):
            continue  # alias of an entire branch
        if isinstance(branch, dict):
            raise ValueError("Use a sequence of switch members, not a mapping")
        if not isinstance(branch, (list, tuple)):
            branch = (branch,)
        names = []
        for member in branch:
            if isinstance(member, str):
                names.append(member)
                continue
            if member.name in definitions or not member.create_object:
                raise ValueError(f"Invalid or duplicate switch definition {member.name}")
            definitions[member.name] = member
            names.append(member.name)
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate member in switch branch {key!r}")
        branches[key] = tuple(names)

    for key in values:
        target = key
        visited = set()
        while target not in branches:
            if target in visited or target not in values:
                raise ValueError(f"Invalid switch branch alias {key!r}")
            visited.add(target)
            target = values[target]
        branches[key] = branches[target]

    if item in definitions:
        raise ValueError("A switch cannot own its selector")
    for names in branches.values():
        for member in names:
            if member not in definitions:
                raise ValueError(f"Unknown switch member {member}")

    return (Switch(item, branches, condition, name), *definitions.values())


def _if_defined_helper(value):
    return None if value is None else True


def if_defined(item, values, not_values=[], name=None):
    if name is None:
        name = f"IF_{item}"
    return switch(item, {None: not_values, True: values}, _if_defined_helper, name)


def if_not_defined(item, values, not_values=[], name=None):
    return if_defined(item, not_values, values, name)


class Switch(ControlDefinition):
    """A variant structural sequence over the containing schema's definitions."""

    def __init__(self, item, branches, condition=_identity, name=None):
        super().__init__(name or f"_SWITCH_{item}")
        self.item = item
        self.fn = condition
        self.values = dict(branches)

    def copy(self, **kwargs):
        arguments = dict(item=self.item, branches=self.values, condition=self.fn, name=self.name)
        arguments.update(kwargs)
        return type(self)(**arguments)

    def select_branch(self, value):
        """Apply the selector transformation once; None is not an empty branch."""
        try:
            return self.values.get(self.fn(value))
        except (TypeError, AttributeError, IndexError, KeyError, ValueError):
            if value is not None:
                raise
            return None  # The transform may require an actual selector value.

    def selected_branch(self, container):
        return self.select_branch(container[self.item](all_values=True))

    def member_allowed(self, item):
        return item.name in (self.selected_branch(item._logical_parent()) or ())

    def structural_values(self, container):
        for name in self.selected_branch(container) or ():
            yield container[name]

    def append_grammar(self, parts, occurrence, allow_incomplete):
        # Compile each real definition once in the surrounding position context.
        members = {name: occurrence(self.container[name])
                   for name in self.member_names()}
        if all(grammar is None for grammar in members.values()):
            return

        selector = self.container[self.item]
        names = tuple(self.container.names())
        if selector._grammar is None or names.index(self.item) >= names.index(self.name):
            raise ValueError(f"Switch {self.name} needs a preceding parsed selector")

        # A complete prefix is observed for every occurrence, even if its
        # selector was omitted. No selector hook or per-branch reset is needed.
        selected = None
        explicit = False

        def choose(_s, _loc, tokens):
            nonlocal selected, explicit
            pairs = [(key, value) for key, value in tokens
                     if (key.key if isinstance(key, Key) else key) == self.item]
            explicit = bool(pairs)
            if explicit:
                parsed = dict_from_parsed(pairs)
                value = parsed_option_value(selector, parsed.get(self.item, parsed.checks.get(self.item)))
            elif selector.is_generated:
                selected = None
                return
            else:
                value = selector.default_value
                if callable(value):
                    selected = None
                    return
                value = selector.normalize_default(value)
            selected = self.select_branch(value)

        prefix = pp.And(parts).add_parse_action(choose)

        def guard(branch):
            return pp.Empty().leave_whitespace().add_condition(
                lambda _s, _loc, _tokens: selected == branch,
                message=f"No matching branch of {self.name}",
            )

        alternatives = [
            pp.And([guard(branch), *(members[name] for name in branch if members[name] is not None)])
            for branch in dict.fromkeys(self.values.values())
        ]
        if allow_incomplete:
            alternatives.append(pp.Empty().leave_whitespace().add_condition(
                lambda _s, _loc, _tokens: not explicit and selected is None
            ))
        parts[:] = [prefix, pp.MatchFirst(alternatives).set_name(f"<variant of {self.item}>")]

    def validate_selector(self, selector, why):
        value = selector(all_values=True)
        if value is not None and self.select_branch(value) is None:
            return DataValidityError(
                f"Unknown variant of {self.name}: {value!r}", path=selector._get_path()
            )

    def member_names(self):
        return dict.fromkeys(itertools.chain.from_iterable(self.values.values()))

    def bind_members(self, container):
        if self.container is not None and self.container is not container:
            raise ValueError(f"Switch {self.name} is already owned by another schema")
        members = [container[name] for name in self.member_names()]
        for member in members:
            if not member.create_object or member._structural_owner not in (None, self):
                raise ValueError(f"Conflicting structural owner of {member.name}")
        for member in members:
            member._structural_owner = self

    def added_to_container(self, container):
        super().added_to_container(container)
        if container is None:
            return
        selector = container[self.item]
        if selector._structural_owner is not None or not selector.is_option or not selector.create_object:
            raise ValueError(f"Invalid selector {self.item}")
        # This callback is derived from the schema, not a declared validator.
        if self.validate_selector not in selector.intrinsic_validators:
            selector.intrinsic_validators += (self.validate_selector,)


class SeparatorDefinition(VirtualDefinition):
    """Basic class for separators"""

    def __repr__(self):
        return "<SEPARATOR>"

    _copy_excluded_args = VirtualDefinition._copy_excluded_args + ["length"]

    def __init__(self, separator_type=None, length=None, write_condition=None, name=None):
        super().__init__(name=name, template="SEPARATOR")
        self.write_condition = write_condition
        if separator_type is not None:
            if length is not None:
                separator_type = Separator(char=separator_type, length=length)
            if isinstance(separator_type, str):
                separator_type = KeywordSeparator(separator_type)
            self.separator_type = separator_type

    def _create_grammar(self, allow_dangerous=False, *, allow_incomplete=False):
        return pp.Suppress(self.separator_type.grammar())

    def _save_to_file(self, file, value, name_in_grammar=None, delimiter=""):
        if self.write_condition and not self.write_condition(value):
            return False
        if not value.is_allowed():
            return False
        if delimiter:
            file.write(str(delimiter))
        self.separator_type.write(file, None)
        return True
