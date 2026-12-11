"""Explicit task definitions for tasks sharing input schemas.

Only non-1:1 task/schema relationships belong here. Standard tasks are exposed
as module-level task metadata beside their IPD factory.
"""

import os
import platformdirs

__path__.append(
    os.path.join(
        platformdirs.user_config_dir("ase2sprkkr", "ase2sprkkr"),
        "tasks",
    )
)
