import pytest
from kkrunner import RunFileState, RunState, RunStore
from ._saved_records import save_snapshot
from kkrunner.files import FileManifest
from kkrunner.runs.manager import RunManager
from kkrunner.runs.records import RunRecord

from ase2sprkkr.outputs.project_results import ProjectResultUnavailableError, load_project_result


def test_later_primary_output_is_not_mistaken_for_uncaptured_history(tmp_path):
    store = RunStore(tmp_path / 'runs')
    manager = RunManager(store)
    input_file = tmp_path / 'run.inp'
    output_file = tmp_path / 'run.out'
    input_file.write_text('input')
    files = FileManifest.from_declarations(directory=tmp_path, input_file=input_file, output_file=output_file)
    record = RunRecord.new(directory=tmp_path, files=files, metadata={'ase2sprkkr': {'task': str('DOS').upper()}}, processing_required=True)
    record = store.save(record)
    record = save_snapshot(record, state=RunState.FINISHED,
                           file_state=RunFileState.DONE, return_code=0)
    output_file.write_text('output from a later calculation')

    class Reader:

        def read_from_file(self, *args, **kwargs):
            raise AssertionError('uncaptured output must never be parsed')
    with pytest.raises(ProjectResultUnavailableError, match='unavailable'):
        load_project_result(manager, record.id)
