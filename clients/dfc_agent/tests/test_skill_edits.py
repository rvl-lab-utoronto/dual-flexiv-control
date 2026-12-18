"""Exact replacements and byte limits for Opus skill design."""

import pytest

from dfc_agent.skill_edits import MAX_EDITS, apply_edits, validate_edits


def test_edits_match_the_original_in_any_order_and_preserve_surrounding_text():
    original = "# α\r\nfirst = 'red'\r\nsecond = 'blue'\r\n# remove\r\n"
    edits = [{"old": "# remove\r\n", "new": ""},
             {"old": "blue", "new": "red"},
             {"old": "red", "new": "blue"}]
    assert apply_edits(original, edits) == "# α\r\nfirst = 'blue'\r\nsecond = 'red'\r\n"


@pytest.mark.parametrize("edits", [
    None, [], {"old": "a", "new": "b"}, [None], [{"old": "", "new": "b"}],
    [{"old": "a", "new": 1}], [{"old": "a", "new": "b", "all": True}],
    [{"old": "a", "new": "b"}] * (MAX_EDITS + 1),
])
def test_invalid_edit_input(edits):
    with pytest.raises(ValueError):
        validate_edits(edits)


@pytest.mark.parametrize("source, edits, reason", [
    ("aaa", [{"old": "aa", "new": "x"}], "multiple"),
    ("abc", [{"old": "ab", "new": "x"}, {"old": "bc", "new": "y"}], "overlap"),
    ("abc", [{"old": "abc", "new": "abc"}], "unchanged"),
    ("abc", [{"old": "abc", "new": " "}], "nonempty"),
])
def test_invalid_replacements(source, edits, reason):
    with pytest.raises(ValueError, match=reason):
        apply_edits(source, edits)


def test_source_limit_applies_to_combined_utf8_size():
    source = "#" + "a" * ((48 << 10) - 3) + "x"
    assert apply_edits(source, [{"old": "x", "new": "é"}]) == source[:-1] + "é"
    with pytest.raises(ValueError, match="48 KiB"):
        apply_edits(source, [{"old": "x", "new": "é"}, {"old": "#", "new": "##"}])
