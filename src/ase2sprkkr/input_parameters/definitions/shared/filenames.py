"""Native SPR-KKR filename handling shared by sections and file manifests."""

import os


def dataset_adsi(parameters):
    """Return native DATSET: DATASET with a nonempty ADSI joined by '_'."""
    control = parameters.CONTROL
    dataset = control.DATASET()
    if dataset is None:
        return None
    adsi = control.ADSI()
    return dataset + (f"_{adsi}" if adsi else "")


def map_filename(option, value):
    if not os.path.isabs(value):
        return value
    # Without an explicit run directory, use this process's cwd. Dropping the
    # parent directory would silently redirect references to a different file.
    return os.path.relpath(value, option._root.directory)
