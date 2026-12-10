from ...sprkkr.bsf import BSFKK
from .bsfek import task_definition as _bsf_task_definition


def task_definition():
    return _bsf_task_definition(BSFKK)
