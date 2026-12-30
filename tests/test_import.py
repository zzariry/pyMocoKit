
def test_import():
    import mocokit
    assert hasattr(mocokit, "Recon")

def test_fix_option():
    import pytest
    from mocokit.cli import buildArgsParser
    from mocokit.recon import FIXES, select_fixes
    parse = lambda *a: select_fixes(buildArgsParser().parse_args(['-i', 'x', *a]).fix)
    assert parse() == FIXES and parse('-fix', 'all') == FIXES and parse('-fix', 'none') == () and parse('-fix', 'phase') == ('phase',)
    with pytest.raises(ValueError):
        select_fixes(('none', 'axes'))
