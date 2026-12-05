"""The table of moments and stretches people mark on a recording's clock."""

from types import SimpleNamespace

import pytest


def test_marks_of_one_name_are_kept_apart_moved_and_removed(tmp_path):
    from macaw.exceptions import ConfigError
    from macaw.project.marks import Mark, marks_of, remove_mark, set_mark

    config = SimpleNamespace(project=SimpleNamespace(marks=tmp_path / "marks.csv"))
    set_mark(config, "003", Mark("touched_cap", 40.0, 41.5, by="ann"))
    set_mark(config, "003", Mark("touched_cap", 10.0, 12.0, "reached up", by="ann"))
    set_mark(config, "003", Mark("touched_cap", 40.0, 43.0, by="ann"), old=Mark("touched_cap", 40.0, 41.5))
    assert [(m.start_s, m.end_s, m.note) for m in marks_of(config, "003")] == [(10.0, 12.0, "reached up"), (40.0, 43.0, "")]
    remove_mark(config, "003", Mark("touched_cap", 10.0, 12.0))
    assert [(m.name, m.start_s) for m in marks_of(config, "003")] == [("touched_cap", 40.0)]
    with pytest.raises(ConfigError, match="cannot end before it starts"):
        set_mark(config, "003", Mark("x", 5.0, 4.0, by="ann"))
    with pytest.raises(ConfigError, match="changed elsewhere"):
        set_mark(config, "003", Mark("x", 1.0, 2.0, by="ann"), old=Mark("y", 1.0, 2.0))
    # a table written by hand needs no note column
    (tmp_path / "marks.csv").write_text("recording,mark,start_s,end_s\n004,cried,3,9\n", encoding="utf-8")
    assert marks_of(config, "004") == [Mark("cried", 3.0, 9.0, "")]
    # written as the other tables people fill, so a spreadsheet program shows é as é
    set_mark(config, "004", Mark("pleuré", 10.0, 11.0, by="ann"))
    assert config.project.marks.read_bytes().startswith(b"\xef\xbb\xbf") and marks_of(config, "004")[-1].name == "pleuré"


def test_a_mark_may_be_a_moment_that_ends_where_it_starts(tmp_path):
    from macaw.exceptions import ConfigError
    from macaw.project.marks import Mark, marks_of, remove_mark, set_mark

    config = SimpleNamespace(project=SimpleNamespace(marks=tmp_path / "marks.csv"))
    set_mark(config, "003", Mark("laughed", 12.5, 12.5, by="ann"))
    set_mark(config, "003", Mark("laughed", 12.5, 14.0, by="ann"), old=Mark("laughed", 12.5, 12.5))
    set_mark(config, "003", Mark("laughed", 3.0, 3.0, "both", by="ann"))
    found = marks_of(config, "003")
    assert [(m.start_s, m.end_s, m.point) for m in found] == [(3.0, 3.0, True), (12.5, 14.0, False)]
    remove_mark(config, "003", Mark("laughed", 3.0, 3.0))
    assert [m.start_s for m in marks_of(config, "003")] == [12.5]
    (tmp_path / "marks.csv").write_text("recording,mark,start_s,end_s\n004,cried,9,3\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="line 2: cried cannot end before it starts"):
        marks_of(config, "004")


def test_a_mark_typed_finer_than_a_millisecond_is_found_from_the_strip(tmp_path):
    from macaw.project.marks import Mark, marks_of, remove_mark, set_mark

    config = SimpleNamespace(project=SimpleNamespace(marks=tmp_path / "marks.csv"))
    (tmp_path / "marks.csv").write_text("recording,mark,start_s,end_s\n003,cried,12.3456,15.333333\n", encoding="utf-8")
    # the strip sends it back rounded to the millisecond
    set_mark(config, "003", Mark("sobbed", 12.346, 15.333, by="ann"), old=Mark("cried", 12.346, 15.333))
    assert [m.name for m in marks_of(config, "003")] == ["sobbed"]
    remove_mark(config, "003", Mark("sobbed", 12.3455, 15.3335))
    assert marks_of(config, "003") == []


def test_marks_changed_at_once_from_two_pages_are_both_kept(tmp_path, monkeypatch):
    import threading
    import time

    from macaw.project import marks as marks_module
    from macaw.project.marks import Mark, marks_of, set_mark

    config = SimpleNamespace(project=SimpleNamespace(marks=tmp_path / "marks.csv"))
    set_mark(config, "003", Mark("old", 1.0, 2.0, by="ann"))
    reading = marks_module._read_frame
    monkeypatch.setattr(marks_module, "_read_frame", lambda path: (time.sleep(0.2), reading(path))[1])
    threads = [threading.Thread(target=set_mark, args=(config, "003", Mark(name, 5.0, 6.0, by="ann"))) for name in ("m1", "m2")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(m.name for m in marks_of(config, "003")) == ["m1", "m2", "old"]


def test_a_table_people_made_is_never_left_half_written(tmp_path, monkeypatch):
    import pandas as pd

    from macaw import people_tables

    path = tmp_path / "marks.csv"
    path.write_text("recording,mark,start_s,end_s\n003,cried,3,9\n", encoding="utf-8")

    def killed(self, target, **kwargs):
        open(target, "w", encoding="utf-8").write("recording,ma")
        raise KeyboardInterrupt

    monkeypatch.setattr(pd.DataFrame, "to_csv", killed)
    with pytest.raises(KeyboardInterrupt):
        people_tables.write_csv(pd.DataFrame({"recording": ["003"]}), path)
    assert path.read_text(encoding="utf-8") == "recording,mark,start_s,end_s\n003,cried,3,9\n"


def test_a_time_left_empty_on_the_strip_is_refused_with_a_reason():
    from macaw.exceptions import ConfigError
    from macaw.interface.pages.segments import mark_edit, on_recording_clock

    with pytest.raises(ConfigError, match="left empty"):
        on_recording_clock({"op": "set", "name": "a", "start": None, "end": 4.0}, (5.0, 1.0))
    with pytest.raises(ConfigError, match="left empty"):
        mark_edit(SimpleNamespace(), "003", {"op": "set", "name": "a", "start": None, "end": None, "was": None}, (5.0, 1.0), "ann")
    assert on_recording_clock({"op": "remove", "name": "a"}, (5.0, 1.0)) == {"op": "remove", "name": "a"}


def test_a_mark_is_kept_with_who_set_it_and_none_is_set_without_a_name(tmp_path):
    from macaw.exceptions import ConfigError
    from macaw.interface.pages.segments import mark_edit
    from macaw.project.marks import Mark, marks_of, set_mark

    config = SimpleNamespace(project=SimpleNamespace(marks=tmp_path / "marks.csv"))
    with pytest.raises(ConfigError, match="Type your name first"):
        set_mark(config, "003", Mark("laughed", 1.0, 1.0))
    with pytest.raises(ConfigError, match="Type your name first"):
        mark_edit(config, "003", {"op": "set", "name": "laughed", "start": 1.0, "end": 1.0, "was": None}, (0.0, 1.0), "  ")
    with pytest.raises(ConfigError, match="Type your name first"):
        mark_edit(config, "003", {"op": "remove", "name": "laughed", "start": 1.0, "end": 1.0}, (0.0, 1.0), None)
    assert not config.project.marks.exists()
    mark_edit(config, "003", {"op": "set", "name": "laughed", "start": 1.0, "end": 1.0, "was": None}, (0.0, 1.0), "ann")
    assert marks_of(config, "003") == [Mark("laughed", 1.0, 1.0, "", "ann")]
    # moved by another person, it is kept with them
    edit = {"op": "set", "name": "laughed", "start": 2.0, "end": 2.0, "was": {"name": "laughed", "a": 1.0, "b": 1.0}}
    mark_edit(config, "003", edit, (0.0, 1.0), "bo")
    assert [(m.start_s, m.by) for m in marks_of(config, "003")] == [(2.0, "bo")]
    assert config.project.marks.read_text(encoding="utf-8-sig").splitlines()[0] == "recording,mark,start_s,end_s,note,by"
