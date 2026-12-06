"""Task-specific configuration expressions."""

from functools import partial


def _requested_task(name, item):
    return item._get_root_container().requested_task_name == name


def RequestedTask(name):
    """Match the requested, rather than effective, input task."""
    return partial(_requested_task, name.upper())
