"""BUG-0003's declared divergence from the C binary.

The port deseasonalizes after the log (log -> d=1 -> deseasonalization, as
art), and so does the C of record since atsw-gui engines/drvarma BUG-0010
(tests/test_deseason_as_the_c.py). These tests run the FROZEN 0.4.1 program,
which still adjusts the raw levels before the log and will not change: with
`-deseason` every number moves, so they are expected to fail. `strict=True`:
if one passes, something changed that should not have.
"""
import pytest

c_deseason_in_levels = pytest.mark.xfail(
    strict=True,
    reason="BUG-0003: the frozen 0.4.1 deseasonalizes the levels before the "
           "log; the port and the C of record do log -> d=1 -> deseasonalization")
