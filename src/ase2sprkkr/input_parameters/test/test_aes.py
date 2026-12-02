from ase2sprkkr.input_parameters.input_parameters import InputParameters


def parameters():
    p = InputParameters.create("AES")
    p.CONTROL.POTFIL = "Fe.pot"
    return p


def test_explicit_options_round_trip():
    p = parameters()
    p.TASK.set({"IT": 2, "CL": "3D", "NEME": 12, "PRINTME": True, "PRINTAME": True})
    text = p.to_string(validate=True)
    assert p._definition.read_from_string(text).to_string() == text
