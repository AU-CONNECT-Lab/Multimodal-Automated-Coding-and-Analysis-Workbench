from __future__ import annotations

import json
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml
from typer.testing import CliRunner

from macaw.cli.main import app
from macaw.config.loader import resolve_config, scaffold_project_config
from macaw.extractors.video.pose.keypoints import PoseExtractor, PoseReviewGate
from macaw.extractors.video.pose.skeleton import STANDARD_JOINTS
from macaw.extractors.video.pose.look_names import named_by_look
from macaw.extractors.video.pose.track_repair import (
    Click,
    PeopleChoice,
    detect_swaps,
    in_areas,
    join_fragments,
    most_in_view,
    named_by_clicks,
    owner_rows,
    rejoined,
    several_people,
    subject_column,
)
from macaw.project.layout import layout_for
from macaw.project.recording import build_recording
from setup_helpers import put, write_setup

FPS = 10.0


def person(track, frames, *, cx=200.0, cy=200.0, size=100.0):
    """A body whose standard joints spread over about size pixels around (cx, cy)."""
    rows = []
    for frame in frames:
        for index, joint in enumerate(STANDARD_JOINTS):
            rows.append(
                {
                    "frame": frame,
                    "t": frame / FPS,
                    "joint": joint,
                    "x": cx + size * ((index % 5) - 2) / 5,
                    "y": cy + size * ((index // 5) - 1.5) / 5,
                    "confidence": 0.9,
                    "track_id": track,
                }
            )
    return rows


def table(*people):
    frame = pd.DataFrame([row for rows in people for row in rows])
    frame["track_id"] = frame["track_id"].astype("Int64")
    return frame


class TestOneTrackPerFrame:
    def test_one_track_per_frame_where_fragments_overlap(self):
        keypoints = table(person(1, range(0, 52)), person(2, range(50, 100), cx=210))
        owned = keypoints[owner_rows(keypoints, [1, 2])]
        assert not owned.duplicated(["frame", "joint"]).any()
        assert owned["frame"].nunique() == 100
        assert set(owned.loc[owned["frame"] == 51, "track_id"]) == {1}

    def test_one_person_in_view_is_not_several(self):
        assert not several_people(table(person(1, range(10)), person(2, range(10, 20))))
        assert several_people(table(person(1, range(10)), person(2, range(5, 15))))


class TestMostInView:
    def test_tracker_fragments_are_joined_and_a_passer_by_is_not(self):
        keypoints = table(
            person(1, range(0, 52)),
            person(2, range(50, 100), cx=210),          # the same person after a hand-over
            person(3, range(20, 30), cx=60, size=160),  # someone walking past, nearer the lens
        )
        choice = most_in_view(keypoints, "child")
        assert choice.people == {"child": [1, 2]} and choice.doubt is None
        assert choice.basis["frames_in_view"] == 100 and choice.basis["rival_frames_in_view"] == 10

    def test_someone_else_in_view_at_least_half_as_long_is_a_doubt_with_where_to_look(self):
        keypoints = table(person(1, range(0, 100)), person(2, range(50, 100), cx=60, size=20))
        choice = most_in_view(keypoints, "child")
        assert choice.people == {"child": [1]}
        assert "in view nearly as long" in choice.doubt and choice.spans == [(5.0, 9.9)]

    def test_one_chosen_but_rarely_in_view_is_a_doubt(self):
        others = [person(track, range(start, start + 14), cx=cx, size=20) for track, start, cx in ((2, 30, 600), (3, 50, 900), (4, 70, 1200))]
        choice = most_in_view(table(person(1, range(0, 30), size=300), *others), "child")
        assert choice.people == {"child": [1]} and "in only 42% of the frames with anyone" in choice.doubt

    def test_nobody_in_view_names_nobody(self):
        assert most_in_view(table(person(1, range(0, 10))).iloc[0:0], "child").people == {}


def answers_by_place(*names):
    """A model that names whoever is left of x 300 as the first name and the rest as the second."""
    def ask(picture):
        return {"person": True, "who": names[0] if picture < 300 else names[1]}
    return ask


def frames_with_place(keypoints):
    """Reads each frame as the x of the person it will be cut around, which the fake model turns into a name."""
    def read(frames):
        for frame in frames:
            yield frame, frame
    return read


class TestNamedByLook:
    def ask_about(self, keypoints, answer, monkeypatch, concurrency=1):
        import macaw.extractors.video.pose.look_names as module

        monkeypatch.setattr(module, "picture_of", lambda image, rows, chain, frame: float(chain.x))
        return named_by_look(keypoints, ["child", "parent"], frames_with_place(keypoints), answer, "the model", concurrency=concurrency)

    def test_pictures_asked_about_several_at_a_time_name_the_same_people(self, monkeypatch):
        alone = self.ask_about(room(), answers_by_place("child", "parent"), monkeypatch)
        assert self.ask_about(room(), answers_by_place("child", "parent"), monkeypatch, concurrency=4) == alone

    def test_a_name_given_on_most_frames_names_the_person(self, monkeypatch):
        choice, record = self.ask_about(room(), answers_by_place("child", "parent"), monkeypatch)
        assert choice.people == {"child": [1, 3], "parent": [2]} and choice.doubt is None
        assert [entry["named"] for entry in record] == ["parent", "child"] and len(record[0]["answers"]) == 5

    def test_a_name_given_to_two_people_goes_to_neither(self, monkeypatch):
        choice, _ = self.ask_about(room(), answers_by_place("parent", "parent"), monkeypatch)
        assert choice.people == {} and "took two people for parent" in choice.doubt and "did not clearly tell child, parent" in choice.doubt

    def test_unsure_answers_leave_the_person_waiting(self, monkeypatch):
        choice, _ = self.ask_about(room(), answers_by_place("unsure", "parent"), monkeypatch)
        assert choice.people == {"parent": [2]}
        assert "did not clearly tell child" in choice.doubt and "unsure 5" in choice.doubt

    def test_someone_in_view_as_long_whom_it_did_not_name_is_a_doubt(self, monkeypatch):
        def ask(picture):
            return {"person": True, "who": "child" if picture < 300 else "parent" if picture < 700 else "unsure"}

        choice, _ = self.ask_about(room(person(9, range(0, 100), cx=800)), ask, monkeypatch)
        assert choice.people == {"child": [1, 3], "parent": [2]}
        assert "tracks [9], which the model did not name, are in view nearly as much" in choice.doubt and choice.spans == [(0.0, 9.9)]

    def test_two_names_for_one_person_name_them_nothing(self, monkeypatch):
        flip = iter(["child", "parent"] * 10)
        choice, _ = self.ask_about(table(person(1, range(0, 100))), lambda picture: {"person": True, "who": next(flip)}, monkeypatch)
        assert choice.people == {}


class TestJoiningFragments:
    def test_a_person_found_again_after_a_break_is_one_chain(self):
        chains = join_fragments(table(person(1, range(0, 40)), person(2, range(60, 100), cx=215)))
        assert [chain.tracks for chain in chains] == [[1, 2]]

    def test_two_people_side_by_side_stay_apart(self):
        chains = join_fragments(table(person(1, range(0, 100)), person(2, range(0, 100), cx=500)))
        assert sorted(chain.tracks for chain in chains) == [[1], [2]]

    def test_a_second_box_on_the_same_person_joins_them(self):
        chains = join_fragments(table(person(1, range(0, 100)), person(2, range(20, 40), cx=210, size=120)))
        assert [chain.tracks for chain in chains] == [[1, 2]]

    def test_someone_appearing_elsewhere_is_not_joined(self):
        chains = join_fragments(table(person(1, range(0, 40)), person(2, range(60, 100), cx=600)))
        assert sorted(chain.tracks for chain in chains) == [[1], [2]]


def room(*extra):
    """Two seated people, the left one lost by the tracker halfway and found as track 3."""
    return table(
        person(1, range(0, 50), cx=100),
        person(3, range(55, 100), cx=105),
        person(2, range(0, 100), cx=500),
        *extra,
    )


def click(person, at, x, y=200.0):
    return Click(person=person, at=at, t=at, x=x, y=y)


class TestNamingByClicks:
    def test_a_click_names_the_person_under_it_for_as_long_as_they_are_followed(self):
        choice = named_by_clicks(room(), [click("child", 1.0, 100), click("parent", 1.0, 500)], 1 / FPS)
        assert choice.people == {"child": [1, 3], "parent": [2]}
        assert choice.doubt is None

    def test_nothing_is_placed_by_position(self):
        assert named_by_clicks(room(), [], 1 / FPS).people == {}

    def test_a_click_on_nobody_or_at_a_moment_without_anyone_is_said(self):
        keypoints = table(person(1, range(0, 50), cx=100))
        nowhere = named_by_clicks(keypoints, [click("child", 1.0, 900)], 1 / FPS)
        assert nowhere.people == {} and "nobody was detected where child clicked at 1 s" in nowhere.doubt
        later = named_by_clicks(keypoints, [click("child", 8.0, 100)], 1 / FPS)
        assert "nobody was detected in the frame where child clicked at 8 s" in later.doubt

    def test_two_names_on_one_person_are_said(self):
        choice = named_by_clicks(room(), [click("child", 1.0, 100), click("parent", 2.0, 102)], 1 / FPS)
        assert choice.people == {"child": [1, 3]} and "child and parent were clicked on the same person" in choice.doubt

    def test_a_click_where_two_people_overlap_names_the_one_clearly_nearest_or_asks_again(self):
        keypoints = table(person(1, range(0, 20), cx=200), person(2, range(0, 20), cx=260))
        near = named_by_clicks(keypoints, [click("child", 1.0, 160)], 1 / FPS)
        assert near.people == {"child": [1]}
        between = named_by_clicks(keypoints, [click("child", 1.0, 230)], 1 / FPS)
        assert between.people == {} and "falls on two people" in between.doubt

    def test_a_lost_person_is_named_again_by_a_second_click(self):
        far = table(person(1, range(0, 40), cx=100), person(5, range(60, 100), cx=700), person(2, range(0, 100), cx=400))
        once = named_by_clicks(far, [click("child", 1.0, 100), click("parent", 1.0, 400)], 1 / FPS)
        assert once.people["child"] == [1] and "tracks [5]" in once.doubt and once.spans == [(6.0, 9.9)]
        twice = named_by_clicks(far, [click("child", 1.0, 100), click("parent", 1.0, 400), click("child", 7.0, 700)], 1 / FPS)
        assert twice.people == {"child": [1, 5], "parent": [2]} and twice.doubt is None

    def test_the_one_left_unnamed_longest_is_the_doubt_however_small(self):
        """Ordered by size, a large passer-by stood in front of a child's lost half and nobody was asked."""
        keypoints = table(
            person(1, range(0, 100), cx=100, size=60), person(2, range(0, 100), cx=500, size=200),
            person(5, range(0, 80), cx=800, size=60), person(7, range(0, 20), cx=300, size=400),
        )
        choice = named_by_clicks(keypoints, [click("child", 1.0, 100), click("parent", 1.0, 500)], 1 / FPS)
        assert "tracks [5]" in choice.doubt and choice.spans == [(0.0, 7.9)]

    def test_someone_back_in_the_same_place_after_a_long_while_is_a_doubt_with_where_to_look(self):
        """The child leaves; half a minute later someone else sits where the child sat."""
        keypoints = table(person(1, range(0, 100), cx=300), person(9, range(400, 600), cx=305), person(2, range(0, 600), cx=700))
        choice = named_by_clicks(keypoints, [click("child", 1.0, 300), click("parent", 1.0, 700)], 1 / FPS)
        assert sorted(choice.people["child"]) == [1, 9]
        back = {subject: found for subject, tracks in choice.people.items() if (found := rejoined(keypoints, tracks))}
        assert back == {"child": [{"from_s": 40.0, "to_s": 59.9, "unseen_s": 30.1, "tracks": [9]}]}
        settings = SimpleNamespace(config=SimpleNamespace(pose=SimpleNamespace(rejoin_review_s=10.0)))
        PoseExtractor._doubt_returns(settings, choice, back)
        assert "child is taken to be back by place after 30 s unseen" in choice.doubt and choice.spans == [(40.0, 59.9)]

    def test_a_short_while_unseen_is_kept_but_not_doubted(self):
        keypoints = table(person(1, range(0, 100), cx=300), person(9, range(150, 300), cx=305))
        back = {"child": rejoined(keypoints, [1, 9])}
        assert back["child"][0]["unseen_s"] == 5.1 and rejoined(room(), [1, 3]) == []
        choice = PeopleChoice(people={"child": [1, 9]})
        PoseExtractor._doubt_returns(SimpleNamespace(config=SimpleNamespace(pose=SimpleNamespace(rejoin_review_s=10.0))), choice, back)
        assert choice.doubt is None and not choice.spans

    def test_each_frame_and_joint_belongs_to_one_person(self):
        keypoints = room(person(4, range(0, 100), cx=110, size=110))
        choice = named_by_clicks(keypoints, [click("child", 1.0, 100), click("parent", 1.0, 500)], 1 / FPS)
        keypoints["subject_id"] = subject_column(keypoints, choice.people)
        assigned = keypoints.dropna(subset=["subject_id"])
        assert not assigned.duplicated(["subject_id", "frame", "joint"]).any()
        assert assigned.loc[assigned.subject_id == "parent", "frame"].nunique() == 100


@pytest.fixture
def project(tmp_path):
    raw = tmp_path / "raw"
    for device in ("parent_cam", "child_cam", "room"):
        put(raw, "003", device, "a.mp4")
    config = tmp_path / "project.yaml"
    scaffold_project_config(config, name="demo", raw_dir=raw, output_dir=tmp_path / "out", roles=("parent", "child"))
    write_setup(config, cameras={
        "parent_cam": {"body": ["parent"], "face": ["parent"]},
        "child_cam": {"body": ["child"], "face": ["child"]},
        "room": {"body": ["parent", "child"], "gaze": ["parent", "child"]},
    })

    def owners(entries):
        resolved = resolve_config(config)
        path = layout_for(resolved).artifacts_dir("003", PoseExtractor.name) / "owners"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(entries), encoding="utf-8")

    def pending():
        resolved = resolve_config(config)
        return PoseReviewGate(resolved).pending(build_recording("003", resolved))

    return SimpleNamespace(config=config, owners=owners, pending=pending, resolved=lambda: resolve_config(config))


def owner(tracks, doubt=None, subject="parent"):
    people = tracks if isinstance(tracks, dict) else {subject: tracks}
    return {"people": people, "chosen_by": {who: "automatic" for who in people}, "doubt": doubt, "spans": []}


def invoke(*args):
    return CliRunner().invoke(app, list(args))


class TestReviewGate:
    def test_clear_without_any_choice_recorded(self, project):
        assert project.pending() is None

    def test_clear_when_nothing_is_in_doubt(self, project):
        project.owners({"parent_cam": owner([1])})
        assert project.pending() is None

    def test_a_doubt_waits_and_says_what_to_run(self, project):
        project.owners({"parent_cam": owner([1], "track 2 is in view nearly as much")})
        reason = project.pending()
        assert "parent_cam" in reason and "macaw name-people -r 003" in reason and "macaw accept-owner -r 003" in reason

    def test_skip_lets_it_through_with_a_note(self, project):
        project.owners({"parent_cam": owner([1], "doubt")})
        data = yaml.safe_load(project.config.read_text(encoding="utf-8"))
        data.setdefault("pose", {})["review"] = "skip"
        project.config.write_text(yaml.safe_dump(data), encoding="utf-8")
        assert project.pending() is None
        resolved = project.resolved()
        notes = PoseReviewGate(resolved).notes(build_recording("003", resolved))
        assert [note.check for note in notes] == ["camera_owner_unreviewed"]

    def test_a_recording_s_own_setting_decides_whether_its_check_waits(self, project):
        from macaw.execution.dag import build_dag
        from macaw.execution.runner import check_gates
        from macaw.project.status import people_waiting

        project.owners({"parent_cam": owner([1], "doubt")})
        resolved = project.resolved()
        dag = build_dag(resolved, [PoseReviewGate.name])
        gates = lambda: {wait.gate for wait in check_gates(resolved, dag, ["003"])[0]}
        listed = lambda: {gate for gate, _ in people_waiting(resolved)[0].get("003", [])}
        assert PoseReviewGate.name in gates() and PoseReviewGate.name in listed()
        folder = project.config.parent / "recordings"
        folder.mkdir(exist_ok=True)
        (folder / "003.yaml").write_text("pose:\n  review: skip\n", encoding="utf-8")
        assert PoseReviewGate.name not in gates() and PoseReviewGate.name not in listed()

    def test_always_holds_every_camera_until_a_person_keeps_it(self, project):
        project.owners({"parent_cam": owner([1]), "child_cam": owner([3], subject="child")})
        data = yaml.safe_load(project.config.read_text(encoding="utf-8"))
        data.setdefault("pose", {})["review"] = "always"
        project.config.write_text(yaml.safe_dump(data), encoding="utf-8")
        reason = project.pending()
        assert "parent_cam" in reason and "child_cam" in reason and "always" in reason
        outcome = invoke("accept-owner", "-c", str(project.config), "-r", "003", "--by", "ann")
        assert outcome.exit_code == 0, outcome.output
        assert project.pending() is None


class TestAcceptOwner:
    def test_keeping_the_choice_clears_the_gate(self, project):
        project.owners({"parent_cam": owner([1, 4], "doubt")})
        outcome = invoke("accept-owner", "-c", str(project.config), "-r", "003", "--by", "ann")
        assert outcome.exit_code == 0, outcome.output
        assert "kept parent_cam as parent tracks 1, 4" in outcome.output
        assert project.pending() is None

    def test_an_acceptance_lapses_when_the_choice_changes(self, project):
        from macaw.extractors.base import PERSON, SOFTWARE

        project.owners({"parent_cam": owner([1], "doubt")})
        invoke("accept-owner", "-c", str(project.config), "-r", "003")
        resolved = resolve_config(project.config)
        assert PoseReviewGate(resolved).decided_by(build_recording("003", resolved)) == PERSON
        project.owners({"parent_cam": owner([2], "doubt")})
        assert project.pending() is not None
        # chosen again without a doubt, it stands as the software's, not as the person's kept before
        project.owners({"parent_cam": owner([2])})
        assert project.pending() is None and PoseReviewGate(resolved).decided_by(build_recording("003", resolved)) == SOFTWARE

    def test_a_file_without_a_choice_is_an_error(self, project):
        project.owners({"parent_cam": owner([1], "doubt")})
        outcome = invoke("accept-owner", "-c", str(project.config), "-r", "003", "--camera", "nope.mp4")
        assert outcome.exit_code != 0


class TestIgnoreArea:
    def ignore(self, project, *args):
        return invoke("ignore-area", "-c", str(project.config), "--camera", "room", *args)

    def test_an_area_is_kept_with_the_setup_and_taken_back_by_its_number(self, project):
        assert "no area to ignore" in self.ignore(project).output
        outcome = self.ignore(project, "--area", "0.75,0,1,0.5")
        assert outcome.exit_code == 0, outcome.output
        assert "room in setup main: 1: 75% to 100% across, 0% to 50% down; apply it with `macaw run -e pose.keypoints`" in outcome.output
        self.ignore(project, "--area", "0,0.8,0.2,1")
        assert project.resolved().setup.ignore == {"room": [(0.75, 0.0, 1.0, 0.5), (0.0, 0.8, 0.2, 1.0)]}
        assert "1: 75% to 100% across" in self.ignore(project).output and "2: 0% to 20% across, 80% to 100% down" in self.ignore(project).output
        assert self.ignore(project, "--remove", "1").exit_code == 0
        assert project.resolved().setup.ignore == {"room": [(0.0, 0.8, 0.2, 1.0)]}
        assert "no area to ignore" in self.ignore(project, "--clear").output
        assert project.resolved().setup.ignore == {} and "ignore" not in (project.config.parent / "setups" / "main.yaml").read_text(encoding="utf-8")

    def test_what_cannot_be_an_area_is_refused_and_the_setup_stays(self, project):
        before = (project.config.parent / "setups" / "main.yaml").read_text(encoding="utf-8")
        for args, why in (
            (("--area", "0.5,0,0.4,1"), "shares of the picture from 0 to 1"),
            (("--area", "0.5,0,1"), "four numbers"),
            (("--area", "left"), "write LEFT,TOP,RIGHT,BOTTOM"),
            (("--remove", "2"), "none numbered 2"),
            (("--area", "0,0,1,1", "--clear"), "give one of"),
        ):
            outcome = self.ignore(project, *args)
            assert outcome.exit_code != 0 and why in str(outcome.exception), args
        outcome = invoke("ignore-area", "-c", str(project.config), "--camera", "nowhere", "--area", "0,0,0.5,0.5")
        assert outcome.exit_code != 0 and "nowhere, which is no camera of this setup" in str(outcome.exception)
        assert (project.config.parent / "setups" / "main.yaml").read_text(encoding="utf-8") == before


class TestNamePeople:
    def name(self, project, *args):
        return invoke("name-people", "-c", str(project.config), "-r", "003", *args)

    def test_clicks_are_kept_with_who_made_them_and_join_the_earlier_ones(self, project):
        outcome = self.name(project, "--camera", "room", "--at", "2.5", "--person", "parent=0.25,0.4", "--person", "child=0.7,0.45", "--by", "ann")
        assert outcome.exit_code == 0, outcome.output
        assert "on room, parent at 2.5 s, child at 2.5 s" in outcome.output and "-e pose.keypoints" in outcome.output
        self.name(project, "--camera", "room", "--at", "9", "--person", "child=0.6,0.5")
        clicks = json.loads(layout_for(project.resolved()).names_path("003").read_text(encoding="utf-8"))["room"]
        assert [(c["person"], c["at"], c["x"], c["y"]) for c in clicks] == [("parent", 2.5, 0.25, 0.4), ("child", 2.5, 0.7, 0.45), ("child", 9.0, 0.6, 0.5)]
        assert clicks[0]["by"].startswith("ann ")
        assert self.name(project, "--camera", "room", "--clear").exit_code == 0
        assert not layout_for(project.resolved()).names_path("003").read_text(encoding="utf-8").strip("{}\n ")

    def test_a_click_typed_to_more_digits_than_shown_is_taken_back_from_the_page(self, project):
        from macaw.interface.pages import naming

        self.name(project, "--camera", "room", "--at", "1234.567", "--person", "parent=0.25,0.4")
        targets = []
        naming.saved(project.resolved(), "003", "room", ["parent", "child"], take_back=lambda target: targets.append(target) or "")
        argv = naming.take_back_command(project.config, "003", "room", targets[0])
        assert invoke(*argv[1:]).exit_code == 0
        assert json.loads(layout_for(project.resolved()).names_path("003").read_text(encoding="utf-8")).get("room", []) == []

    def test_one_click_is_taken_back_and_the_others_stay(self, project):
        self.name(project, "--camera", "room", "--at", "2.5", "--person", "parent=0.25,0.4", "--person", "child=0.7,0.45")
        self.name(project, "--camera", "room", "--at", "9", "--person", "child=0.6,0.5")
        outcome = self.name(project, "--camera", "room", "--remove", "--at", "2.5", "--person", "child")
        assert outcome.exit_code == 0 and "took back 1 click on room at 2.5 s" in outcome.output, outcome.output
        clicks = json.loads(layout_for(project.resolved()).names_path("003").read_text(encoding="utf-8"))["room"]
        assert [(c["person"], c["at"]) for c in clicks] == [("parent", 2.5), ("child", 9.0)]
        assert "took back 1 click" in self.name(project, "--camera", "room", "--remove", "--at", "2.5").output
        missing = self.name(project, "--camera", "room", "--remove", "--at", "4")
        assert missing.exit_code != 0 and "no click on room at 4 s" in str(missing.exception)

    @pytest.mark.parametrize("args, reason", [
        (["--camera", "nope", "--at", "1", "--person", "parent=0.1,0.1"], "not a camera of 003"),
        (["--camera", "parent_cam", "--at", "1", "--person", "child=0.1,0.1"], "reads parent_cam for parent, not child"),
        (["--camera", "room", "--at", "1", "--person", "parent=1.5,0.1"], "from 0 to 1"),
        (["--camera", "room", "--at", "1", "--person", "parent=left"], "ROLE=X,Y"),
        (["--camera", "room", "--person", "parent=0.1,0.1"], "--at"),
    ])
    def test_a_click_that_cannot_be_read_one_way_is_refused(self, project, args, reason):
        outcome = self.name(project, *args)
        assert outcome.exit_code != 0 and reason in str(outcome.exception)


class TestReportPage:
    def test_the_page_shows_who_is_on_camera_and_what_is_in_doubt(self, project):
        from macaw.qc.report import write_recording_report

        project.owners({"room": owner({"parent": [1, 3], "child": [2]}, "tracks [7], which nobody was clicked on, are in view")})
        page, summary = write_recording_report(project.resolved(), "003")
        text = page.read_text(encoding="utf-8")
        assert "room" in text and "1, 3" in text and "which nobody was clicked on" in text
        assert "pose.review" in summary["waiting"]
        # the style sheet is written as it is, not escaped as text
        assert "details > summary" in text and "&gt; summary" not in text


class TestCloseAndIgnored:
    def test_two_people_close_together_jittering_are_not_swapped(self):
        rng = __import__("numpy").random.default_rng(0)
        keypoints = table(person(1, range(300), cx=400, size=150), person(2, range(300), cx=401, size=150))
        keypoints["x"] += rng.normal(0, 4, len(keypoints))
        keypoints["y"] += rng.normal(0, 4, len(keypoints))
        assert detect_swaps(keypoints, max_gap_s=1.0) == []

    def test_an_ignored_area_takes_whole_tracks_or_single_frames_where_ids_only_number_a_frame(self):
        # slot 1 is the person in the corner for 60 frames and a participant for 40
        keypoints = table(person(1, range(0, 60), cx=900), person(1, range(60, 100), cx=200), person(0, range(0, 100), cx=500))
        area = [(800.0, 0.0, 1000.0, 400.0)]
        whole = in_areas(keypoints, area, whole_tracks=True)
        assert set(keypoints.loc[whole, "frame"]) == set(range(100)) and set(keypoints.loc[whole, "track_id"]) == {1}
        single = in_areas(keypoints, area, whole_tracks=False)
        assert set(keypoints.loc[single, "frame"]) == set(range(60)) and set(keypoints.loc[single, "track_id"]) == {1}


def points(subject, track, frames, cx):
    """Two corners of a body box 100 px wide around cx, as pose.keypoints writes its points."""
    return [{"video": "room", "subject_id": subject, "track_id": track, "frame": frame, "t": frame / FPS, "joint": joint,
             "x": cx + side * 50.0, "y": 200.0 + side * 100.0}
            for frame in frames for joint, side in (("left_ankle", -1), ("right_eye", 1))]


def lap_points(subject, track, frames, cx):
    """A body box 80 px wide and 180 high around cx, inside the box points gives, as a child on a lap."""
    return [{"video": "room", "subject_id": subject, "track_id": track, "frame": frame, "t": frame / FPS, "joint": joint,
             "x": cx + side * 40.0, "y": 210.0 + side * 90.0}
            for frame in frames for joint, side in (("left_ankle", -1), ("right_eye", 1))]


class TestKeptAfterRerun:
    """A naming kept as it stood carries to pose run again where each person's box is where it was."""

    DOUBT = "child clicked at 3 s falls on two people; click where they do not overlap"

    @pytest.fixture
    def rerun(self, project):
        def write(rows, people, doubt=self.DOUBT, cuts=(), duration_s=10.0):
            resolved = project.resolved()
            layout = layout_for(resolved)
            path = layout.keypoints_path("003") / f"{PoseExtractor.name}.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_parquet(path, index=False)
            info = layout.artifacts_dir("003", "prep.media") / "prep.json"
            info.parent.mkdir(parents=True, exist_ok=True)
            info.write_text(json.dumps({"recording_id": "003", "t_origin_s": 0.0, "duration_s": duration_s, "sample_rate": 16000,
                                        "cuts": [list(span) for span in cuts]}), encoding="utf-8")
            project.owners({"room": owner(people, doubt)})

        return write

    def keep(self, project):
        outcome = invoke("accept-owner", "-c", str(project.config), "-r", "003", "--by", "ann")
        assert outcome.exit_code == 0, outcome.output

    def carried(self, project):
        resolved = project.resolved()
        return [note for note in PoseReviewGate(resolved).notes(build_recording("003", resolved)) if note.check == "camera_owner_carried"]

    def test_tracks_numbered_anew_on_the_same_people_keep_it(self, project, rerun):
        rerun(points("parent", 1, range(100), 100) + points("child", 2, range(100), 400), {"parent": [1], "child": [2]})
        assert project.pending() is not None
        self.keep(project)
        assert project.pending() is None and not self.carried(project)
        rerun(points("parent", 7, range(100), 102) + points("child", 9, range(100), 398), {"parent": [7], "child": [9]})
        assert project.pending() is None
        (note,) = self.carried(project)
        assert "room: who is who, kept as it stood by ann" in note.message and note.details["alike"] == 1.0

    def test_two_people_exchanged_wait_again(self, project, rerun):
        rerun(points("parent", 1, range(100), 100) + points("child", 2, range(100), 400), {"parent": [1], "child": [2]})
        self.keep(project)
        rerun(points("child", 7, range(100), 100) + points("parent", 9, range(100), 400), {"parent": [9], "child": [7]})
        assert "room" in project.pending()

    def test_someone_seen_briefly_found_for_a_moment_longer_keeps_it_but_not_a_moment_given_away(self, project, rerun):
        parent = points("parent", 1, range(100), 100)
        rerun(parent + points("child", 2, range(40), 400), {"parent": [1], "child": [2]})
        self.keep(project)
        # 0.8 s more of a child seen for 4 s, boxes no one was named in before: a fifth of their frames, under a second
        rerun(points("parent", 7, range(100), 100) + points("child", 9, range(48), 400), {"parent": [7], "child": [9]})
        assert project.pending() is None and self.carried(project)[0].details["differ_s"] == 0.8
        # the two exchanged for 0.8 s of the child's: under a second, but a fifth of the child's boxes went to someone else
        swapped = [frame for frame in range(100) if not 32 <= frame <= 39]
        moved = points("parent", 7, swapped, 100) + points("parent", 8, range(32, 40), 400)
        rerun(moved + points("child", 9, range(32), 400) + points("child", 10, range(32, 40), 100), {"parent": [7, 8], "child": [9, 10]})
        assert "room" in project.pending()

    def test_a_new_kind_of_doubt_or_other_people_named_wait_again(self, project, rerun):
        rows = points("parent", 1, range(100), 100) + points("child", 2, range(100), 400)
        rerun(rows, {"parent": [1], "child": [2]})
        self.keep(project)
        # the same kind of doubt with other numbers holds
        rerun(rows, {"parent": [1, 5], "child": [2]}, doubt=self.DOUBT.replace("3 s", "4 s"))
        assert project.pending() is None
        rerun(rows, {"parent": [1, 5], "child": [2]}, doubt=self.DOUBT + "; parent is taken to be back by place after 30 s unseen: check it is still them")
        assert "a new kind of doubt (parent is taken to be back by place after 30 s unseen)" in project.pending()
        rerun(points("parent", 1, range(100), 100), {"parent": [1]}, doubt=self.DOUBT)
        assert "room" in project.pending()

    def lapsed(self, project):
        resolved = project.resolved()
        return [note.message for note in PoseReviewGate(resolved).notes(build_recording("003", resolved)) if note.check == "camera_owner_lapsed"]

    def test_frames_analysed_now_but_not_when_it_was_kept_count_against_it(self, project, rerun):
        kept = [frame for frame in range(100) if not 50 <= frame <= 69]
        rerun(points("parent", 1, kept, 100) + points("child", 2, kept, 400), {"parent": [1], "child": [2]}, cuts=[(5.0, 7.0)])
        self.keep(project)
        entry = json.loads(layout_for(project.resolved()).camera_owners_accepted_path("003").read_text(encoding="utf-8"))["room"]
        assert "cuts" not in entry and entry["doubts"] == ["child clicked at # s falls on two people", "click where they do not overlap"]
        assert (layout_for(project.resolved()).decided_boxes_path("003", "x").parent / entry["boxes"]).is_file()
        # the cut moved half a second later: half a second nobody looked at, within a second
        moved = [frame for frame in range(100) if not 55 <= frame <= 69]
        rerun(points("parent", 7, moved, 100) + points("child", 9, moved, 400), {"parent": [7], "child": [9]}, cuts=[(5.5, 7.0)])
        assert project.pending() is None and self.carried(project)[0].details["differ_s"] == 0.5
        # the cut taken back: two seconds nobody looked at when it was kept
        rerun(points("parent", 7, range(100), 100) + points("child", 9, range(100), 400), {"parent": [7], "child": [9]})
        assert "2.0 s differ" in project.pending()
        (said,) = self.lapsed(project)
        assert said.startswith("room: who is who was kept as it stood by ann, but pose ran again") and "child's box is where it was in 80.0%" in said

    def test_frames_no_longer_analysed_are_not_held_against_it(self, project, rerun):
        rerun(points("parent", 1, range(100), 100) + points("child", 2, range(100), 400), {"parent": [1], "child": [2]})
        self.keep(project)
        # a shorter analysed part, and a stretch cut out of it
        now = [frame for frame in range(80) if not 20 <= frame <= 29]
        rerun(points("parent", 7, now, 100) + points("child", 9, now, 400), {"parent": [7], "child": [9]}, cuts=[(2.0, 3.0)], duration_s=8.0)
        assert project.pending() is None and self.carried(project)[0].details["differ_s"] == 0.0

    def test_one_on_the_others_lap_in_both_runs_is_not_given_away(self, project, rerun):
        lap = points("parent", 1, range(100), 100) + points("child", 2, range(10), 110) + points("child", 2, range(10, 100), 400)
        rerun(lap, {"parent": [1], "child": [2]})
        self.keep(project)
        renumbered = [{**row, "track_id": row["track_id"] + 6} for row in lap]
        rerun(renumbered, {"parent": [7], "child": [8]})
        assert project.pending() is None and self.carried(project)[0].details["given"] == 0.0
        # exchanged on the lap and off it: the boxes of each go to the other
        swapped = points("child", 7, range(100), 100) + points("parent", 8, range(10), 110) + points("parent", 8, range(10, 100), 400)
        rerun(swapped, {"parent": [8], "child": [7]})
        assert "room" in project.pending() and self.lapsed(project)

    def test_the_names_changing_places_on_a_lap_wait_again(self, project, rerun):
        lap = points("parent", 1, range(100), 100) + lap_points("child", 2, range(100), 100)
        rerun(lap, {"parent": [1], "child": [2]})
        self.keep(project)
        rerun([{**row, "track_id": row["track_id"] + 6} for row in lap], {"parent": [7], "child": [8]})
        assert project.pending() is None
        # for 3 s the parent's name sits on the child's box and the child's on the parent's
        exchanged = (lap_points("parent", 7, range(30), 100) + points("parent", 7, range(30, 100), 100)
                     + points("child", 8, range(30), 100) + lap_points("child", 8, range(30, 100), 100))
        rerun(exchanged, {"parent": [7], "child": [8]})
        assert "room" in project.pending() and self.lapsed(project)

    def test_the_very_tracks_kept_wait_for_a_new_kind_of_doubt_or_a_part_nobody_looked_at(self, project, rerun):
        rows = points("parent", 1, range(80), 100) + points("child", 2, range(80), 400)
        rerun(rows, {"parent": [1], "child": [2]}, duration_s=8.0)
        self.keep(project)
        rerun(rows, {"parent": [1], "child": [2]}, duration_s=8.0)
        assert project.pending() is None and not self.carried(project)
        rerun(rows, {"parent": [1], "child": [2]}, doubt=self.DOUBT + "; parent is taken to be back by place after 30 s unseen: check it is still them",
              duration_s=8.0)
        assert "a new kind of doubt (parent is taken to be back by place after 30 s unseen)" in project.pending()
        # the analysed part two seconds longer, the tracks running on under the same numbers
        rerun(points("parent", 1, range(100), 100) + points("child", 2, range(100), 400), {"parent": [1], "child": [2]})
        assert "2.0 s differ" in project.pending()
        (said,) = self.lapsed(project)
        assert "but pose ran again: child's box" in said

    def test_a_camera_offset_moved_counts_only_the_frames_analysed_now(self, project, rerun):
        rerun(points("parent", 1, range(100), 100) + points("child", 2, range(100), 400), {"parent": [1], "child": [2]})
        self.keep(project)
        # the same pictures 0.8 s earlier on the recording's clock: 0.8 s at the start no longer analysed, 0.8 s at the end new
        moved = [{**row, "track_id": row["track_id"] + 6, "t": row["t"] - 0.8}
                 for row in points("parent", 1, range(8, 108), 100) + points("child", 2, range(8, 108), 400)]
        rerun(moved, {"parent": [7], "child": [8]})
        assert project.pending() is None and self.carried(project)[0].details["differ_s"] == 0.8


def test_a_doubt_is_the_same_kind_whatever_its_numbers_how_many_times_and_which_of_several_says_what_to_do():
    from macaw.extractors.video.pose.kept_naming import doubt_kinds

    before = "child clicked at 3 s falls on two people; parent is taken to be back by place after 30 s unseen (2 times); child is taken to be back by place after 14 s unseen: check it is still them"
    after = "child clicked at 4 s falls on two people; child is taken to be back by place after 20 s unseen (3 times); parent is taken to be back by place after 12 s unseen: check it is still them"
    assert doubt_kinds(before) == doubt_kinds(after) == [
        "child clicked at # s falls on two people", "child is taken to be back by place after # s unseen",
        "parent is taken to be back by place after # s unseen"]


def test_what_a_suggestion_says_of_each_person_is_not_a_kind_of_doubt():
    from macaw.extractors.video.pose.kept_naming import doubt_kinds

    before = ("suggested by head motion where they are already named (parent at x 300, z 2.1 against -0.5; child at x 900, z 1.5 "
              "against 0.3, weak); not yet checked by a person")
    after = ("suggested by head motion where they are already named (child at x 280, z 1.1 against 0.4, weak; parent at x 910, "
             "z 2.6 against -1.2); not yet checked by a person")
    assert doubt_kinds(before) == doubt_kinds(after) == ["not yet checked by a person", "suggested by head motion where they are already named"]
    unplaced = after.replace("); not yet", "), child not placed; not yet")
    assert "suggested by head motion where they are already named, child not placed" in doubt_kinds(unplaced)
