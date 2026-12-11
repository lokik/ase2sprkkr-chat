"""Input-parameter schema definitions.

A public module exports a parameterless ``definition()`` factory, and,
for a one-to-one task, ``task = TaskDefinition(...)``. Optional
``task_selectors`` declares native TASK keywords (default: module name).
The registry caches the factory result and reads metadata independently.
A factory may instantiate a specialized InputParametersDefinition subclass.
Shared schemas have no co-located task; their tasks are declared separately.
Existing class-based and legacy user factories are read for compatibility.

Use InputValueDefinition as V and InputSectionDefinition as Section in
definition modules. Import grammar types from common.grammar_types, task
metadata from task_definition and shared sections from definitions.sections.
Only immediate modules are registered; put supporting code in packages.
Callback arguments expose _parent, _root and _logical_parent for navigation.
"""

import os
import platformdirs

__path__.append(
    os.path.join(
        platformdirs.user_config_dir("ase2sprkkr", "ase2sprkkr"),
        "input_parameters",
    )
)
