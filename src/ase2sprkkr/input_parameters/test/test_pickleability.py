import inspect
import pickle

import pytest

from ...potentials.definitions.potential import potential_definition
from ..definitions.sections import ENERGY, TAU
from ...common.configuration_expressions import Value
from ..input_parameters import InputParameters


def _schema_for(task):
    task_definition = InputParameters.task_registry[task]
    return InputParameters.input_parameters_registry.definition_for_task(task_definition)


DEFINITION_HOOK_ATTRIBUTES = (
    "_default_value",
    "is_optional",
    "is_required",
    "write_condition",
    "condition",
)

TYPE_HOOK_ATTRIBUTES = (
    "condition",
    "after_convert",
    "free_header",
)


def _iter_definition_nodes(root, seen=None):
    if seen is None:
        seen = set()
    stack = [root]

    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        yield node

        members = getattr(node, "members", None)
        if callable(members):
            stack.extend(members())

        for attr in ("type", "grammar_type"):
            child = getattr(node, attr, None)
            if child is not None and not inspect.isclass(child):
                stack.append(child)


def _iter_callback_hooks(root, seen=None):
    for node in _iter_definition_nodes(root, seen):
        node_name = getattr(node, "name", node.__class__.__name__)
        for attr in DEFINITION_HOOK_ATTRIBUTES:
            hook = getattr(node, attr, None)
            if callable(hook):
                yield f"{node_name}.{attr}", hook

        for index, hook in enumerate(getattr(node, "validators", ())):
            yield f"{node_name}.validators[{index}]", hook

        node_type = getattr(node, "type", None)
        if node_type is not None:
            for attr in TYPE_HOOK_ATTRIBUTES:
                hook = getattr(node_type, attr, None)
                if callable(hook):
                    yield f"{node_name}.type.{attr}", hook


class TestDefinitionCallbacks:
    def test_callbacks_are_pickleable(self):
        roots = [
            potential_definition,
            TAU(),
            ENERGY(emin=.7, emax=Value("ENERGY.EMIN")),
            ENERGY(eminev=-8., emaxev=5.),
            _schema_for("TORQUE"),
            _schema_for("JXC"),
        ]
        for root in roots:
            for path, hook in _iter_callback_hooks(root):
                try:
                    pickle.dumps(hook)
                except (pickle.PicklingError, AttributeError, TypeError) as error:
                    pytest.fail(f"{path}: {error}")


class TestInputParametersPickle:
    def test_scf_input_parameters_definition_pickle(self):
        # The runtime InputParameters pickle round-trip is covered in
        # test_task_registry.test_input_parameters_registry_snapshots_result_defaults.
        pickle.dumps(_schema_for("SCF"))

    def test_uninitialized_container_dunder_lookup_does_not_recurse(self):
        obj = object.__new__(InputParameters)

        with pytest.raises(AttributeError):
            getattr(obj, "__setstate__")
