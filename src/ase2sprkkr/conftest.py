import os

import pytest

# Exercise the new spglib exception API in both local tests and CI.
os.environ["SPGLIB_OLD_ERROR_HANDLING"] = "0"

# pytest sorting stuff to run the fast tests first

def pytest_collection_modifyitems(items):
    items.sort(
        key=lambda item: item.get_closest_marker("slow") is not None
    )

def pytest_configure(config):
    # Matplotlib < 3.10 uses deprecated pyparsing spellings.
    from importlib.metadata import PackageNotFoundError, version
    from packaging.version import Version
    import pyparsing as pp
    try:
        if Version(version("matplotlib")) < Version("3.10") and hasattr(pp, "PyparsingDeprecationWarning"):
            config.addinivalue_line("filterwarnings",
                r"ignore::pyparsing.PyparsingDeprecationWarning:matplotlib[.]_(mathtext|fontconfig_pattern)$")
            config.addinivalue_line("filterwarnings",
                r"ignore:^'parseAll' argument is deprecated, use 'parse_all'$:pyparsing.PyparsingDeprecationWarning:pyparsing[.]util$")
    except PackageNotFoundError:
        pass

    config.addinivalue_line(
        "markers",
        "slow: marks tests as slow",
    )
    config.addinivalue_line(
        "markers",
        "smoke: representative, self-contained smoke test",
    )


@pytest.fixture
def without_pyparsing_memoization():
    # matplotlib enables global packrat caching, whose lock serializes parse actions.
    # Exercise overlapping independent grammars without changing other tests.
    import pyparsing as pp
    with pp.testing.reset_pyparsing_context():
        pp.ParserElement.disable_memoization()
        yield
