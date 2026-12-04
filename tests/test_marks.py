"""The table of moments and stretches people mark on a recording's clock."""

from types import SimpleNamespace

import pytest


def test_marks_of_one_name_are_kept_apart_moved_and_removed(tmp_path):
    from macaw.exceptions import ConfigError
    from macaw.project.marks import Mark, marks_of, remove_mark, set_mark

    config = SimpleNamespace(project=SimpleNamespace(marks=tmp_path / "marks.csv"))
    set_mark(config, "003", Mark("touched_cap", 40.0, 41.5))
    set_mark(config, "003", Mark("touched_cap", 10.0, 12.0, "reached up"))
    set_mark(config, "003", Mark("touched_cap", 40.0, 43.0), old=Mark("touched_cap", 40.0, 41.5))
    assert [(m.start_s, m.end_s, m.note) for m in marks_of(config, "003")] == [(10.0, 12.0, "reached up"), (40.0, 43.0, "")]
    remove_mark(config, "003", Mark("touched_cap", 10.0, 12.0))
    assert [(m.name, m.start_s) for m in marks_of(config, "003")] == [("touched_cap", 40.0)]
    with pytest.raises(ConfigError, match="cannot end before it starts"):
        set_mark(config, "003", Mark("x", 5.0, 4.0))
    with pytest.raises(ConfigError, match="changed elsewhere"):
        set_mark(config, "003", Mark("x", 1.0, 2.0), old=Mark("y", 1.0, 2.0))
    # a table written by hand needs no note column
    (tmp_path / "marks.csv").write_text("recording,mark,start_s,end_s\n004,cried,3,9\n", encoding="utf-8")
    assert marks_of(config, "004") == [Mark("cried", 3.0, 9.0, "")]
    # written as the other tables people fill, so a spreadsheet program shows é as é
    set_mark(config, "004", Mark("pleuré", 10.0, 11.0))
    assert config.project.marks.read_bytes().startswith(b"\xef\xbb\xbf") and marks_of(config, "004")[-1].name == "pleuré"


def test_a_mark_may_be_a_moment_that_ends_where_it_starts(tmp_path):
    from macaw.exceptions import ConfigError
    from macaw.project.marks import Mark, marks_of, remove_mark, set_mark

    config = SimpleNamespace(project=SimpleNamespace(marks=tmp_path / "marks.csv"))
    set_mark(config, "003", Mark("laughed", 12.5, 12.5))
    set_mark(config, "003", Mark("laughed", 12.5, 14.0), old=Mark("laughed", 12.5, 12.5))
    set_mark(config, "003", Mark("laughed", 3.0, 3.0, "both"))
    found = marks_of(config, "003")
    assert [(m.start_s, m.end_s, m.point) for m in found] == [(3.0, 3.0, True), (12.5, 14.0, False)]
    remove_mark(config, "003", Mark("laughed", 3.0, 3.0))
    assert [m.start_s for m in marks_of(config, "003")] == [12.5]
    (tmp_path / "marks.csv").write_text("recording,mark,start_s,end_s\n004,cried,9,3\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="line 2: cried cannot end before it starts"):
        marks_of(config, "004")
