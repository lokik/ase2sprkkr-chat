"""Common parent for all specialized readers and outputs and
default reader for the tasks without specialized reader and output."""

import os

from ..task_result import TaskResult, KkrOutputReader
from ..sprkkr_output_reader import SprKkrOutputParser


class DefaultResult(TaskResult):
    pass


class ObservedHeaderStream:
    """Observe decoded lines consumed by the common header parser."""

    def __init__(self, source, on_line):
        self.source = source
        self.on_line = on_line

    async def readline(self):
        line = await self.source.readline()
        if line:
            self.on_line(line.decode("utf-8", errors="replace"))
        return line

    def __fspath__(self):
        return os.fspath(self.source)

    def __getattr__(self, name):
        return getattr(self.source, name)


class DefaultOutputParser(SprKkrOutputParser):
    async def read_output(self, stdout, result):
        await self.read_commons(stdout, result)
        # just consume the whole rest of output

        result.output_lines = []
        async for line in stdout:
            result.output_lines.append(line.decode("utf8").rstrip())
        return result


class DefaultOutputReader(KkrOutputReader):
    result_class = DefaultResult
    parser_class = DefaultOutputParser
