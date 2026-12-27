import pytest

from comfy_extras.nodes_string import RegexExtract


@pytest.mark.parametrize("mode,pattern,expected,items", [
    ("First Match", r"<image>.*?</image>", "<image>one</image>", ["<image>one</image>"]),
    ("All Matches", r"<image>(.*?)</image>", "one\ntwo", ["one", "two"]),
    ("All Matches", r"<image>(.*?)(</image>)", "one\ntwo", ["one", "two"]),
    ("First Group", r"<image>(.*?)</image>", "one", ["one"]),
    ("All Groups", r"<image>(.*?)</image>", "one\ntwo", ["one", "two"]),
    ("All Groups", r"<missing>(.*?)</missing>", "", []),
    ("All Groups", "(", "", []),
])
def test_extract_keeps_joined_output_and_exposes_individual_matches(mode, pattern, expected, items):
    output = RegexExtract.execute("<image>one</image>\n<image>two</image>", pattern, mode, False, False, True, 1)
    assert output.args == (expected, items)
