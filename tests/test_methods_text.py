from __future__ import annotations

import re

import pytest

from macaw.config.schema import MacawConfig
from macaw.project.manifest import FeatureManifest, FeatureSpec
from macaw.qc import boilerplate
from macaw.qc.boilerplate import describe, load_references, render, write_methods
from macaw.store.schema import Scale


def spec(extractor, name, backend=None, version=None, software=None, **params):
    return FeatureSpec(
        name=name, description="", unit=None, scale=Scale.EVENT, group=extractor.split(".")[0], extractor=extractor,
        extractor_version="0.1.0", backend=backend, backend_version=version, params=params, software=software or {},
    )


def praat(version, date=None):
    return {"Praat": {"version": version, "date": date}}


def config(**sections):
    base = {"project": {"name": "t", "raw_dir": "raw", "output_dir": "out", "roles": ["parent", "child"]}}
    return MacawConfig.model_validate({**base, **sections})


def manifest(*specs):
    out = FeatureManifest()
    out.extend(list(specs))
    return out


def face_check(spec_, backend):
    spec_.params["backend"] = backend
    return spec_


EVERYTHING = manifest(
    spec("prep.media", "n_media"), spec("prep.video", "n_videos"),
    spec("prosody.frame", "f0_hz", "parselmouth", "0.4.7"), spec("prosody.frame", "hnr_db", "parselmouth", "0.4.7"),
    spec("prosody.frame", "f1_hz", "parselmouth", "0.4.7"),
    spec("prosody.voice_report", "jitter_local", "parselmouth", "0.4.7", software=praat("6.1.38")),
    spec("prosody.standard_sets", "egemaps_x", "opensmile", "2.6.0"), spec("prosody.standard_sets", "compare_x", "opensmile", "2.6.0"),
    spec("text.asr", "n_words", "whisperx", "3.4"),
    spec("text.features", "mlu_words", embedding_model="all-MiniLM-L6-v2"),
    spec("turns.structure", "n_turns"), spec("turns.transitions", "fto_s"), spec("turns.entropy", "speaker_entropy_bits"),
    spec("coding.layer_a", "n_turn_internal_pauses"),
    spec(
        "coding.judge", "n_units_judged", "ollama", "qwen3:14b@abc", codebook="acts", codebook_unit="utterance",
        provider="ollama", n_samples=5, temperature=0.3, review_threshold=0.7, context_units=5,
    ),
    spec("pose.detect", "n_videos_read", "yolo", "8.4"), spec("pose.keypoints", "detection_rate", "yolo", "8.4"),
    spec("pose.kinematics", "hand_distance"), spec("motion.mea", "motion_energy"),
    spec("face.au", "au01", "pyfeat", "2.1.5", model="v1"), spec("face.au", "face_yaw_deg", "pyfeat", "2.1.5", model="v1"),
    spec("face.au", "gaze_yaw_deg", "pyfeat", "2.1.5", model="v1"),
    face_check(spec("face.au_check", "au12_agreement", "pyfeat", "2.1.5", model="v1", check_backend="pyfeat", check_model="v2"), "pyfeat"),
    spec("face.movement", "mouth_opening"),
    spec("my.plugin", "thing", "mine", "1.0"),
)
ALL_ON = config(
    segment={"task_start_s": 30, "task_end_s": 630},
    prosody={"f0_range_by_role": {"child": [150, 600]}},
    text={"language": "en"},
    turns={"window_s": 60, "window_hop_s": 30},
    coding={"backchannel_lexicon": ["mhm", "yeah"]},
    pose={"backend": "yolo", "model": "models/yolo11x-pose.pt"},
)


def test_every_step_renders_and_every_citation_is_in_the_reference_list():
    references = boilerplate.with_versions(load_references(), EVERYTHING)
    text, used = render(describe(EVERYTHING, ALL_ON), references)
    assert "[" not in re.sub(r"\(.*?\)", "", text.split("## References")[0])
    assert set(used) <= set(references) and "boersma_praat_6_1_38" in used
    assert {"bain2023", "radford2023", "eyben2016", "schuller2016", "reimers2019", "abdelrahman2023", "zhang2022"} <= set(used)
    assert "from 30 s to 630 s" in text and "child 150 to 600 Hz" in text and "yolo11x-pose.pt" in text
    assert "my.plugin 0.1.0 extractor, backend mine 1.0" in text
    assert "v2 models were run on the same faces" in text
    assert "Each utterance was coded with the codebook \"acts\" by the language model qwen3:14b@abc" in text
    assert "coded five times at temperature 0.3" in text


def test_only_what_ran_is_described():
    text, used = render(describe(manifest(spec("turns.structure", "n_turns")), config()), load_references())
    assert "## Turn-taking" in text and "## Voice" not in text and "## Body" not in text
    assert used == []


def test_neighbouring_citations_share_one_pair_of_brackets():
    text, _ = render(describe(manifest(spec("prosody.voice_report", "x", "parselmouth", "0.0.1")), config()), load_references())
    assert "(Boersma & Weenink, n.d.; Jadoul et al., 2018)" in text


def test_references_are_in_apa_order_and_shape():
    references = load_references()
    assert boilerplate.formatted(references["heldner2010"]) == (
        "Heldner, M., & Edlund, J. (2010). Pauses, gaps and overlaps in conversations. Journal of Phonetics, 38(4), 555-568."
    )
    assert boilerplate.formatted(references["lugaresi2019"]).startswith("Lugaresi, C., Tang, J.,")
    assert boilerplate._initials("Chang, Chuo-Ling") == "Chang, C.-L."


@pytest.mark.parametrize("embedding, expected", [(None, False), ("all-MiniLM-L6-v2", True)])
def test_embeddings_are_mentioned_only_when_made(embedding, expected):
    text, _ = render(describe(manifest(spec("text.features", "mlu_words", embedding_model=embedding)), config()), load_references())
    assert ("sentence-transformers" in text) is expected


@pytest.mark.parametrize(
    "params, expected",
    [
        ({}, "of the words used by at least two speakers"),
        ({"exclude_words": "english_stopwords"}, "excluding English function words, fillers and backchannels, used"),
        ({"first_use_words": "topic.txt", "first_use_min_speakers": 3}, "researcher-supplied list used by at least three"),
    ],
)
def test_the_first_use_rule_that_ran_is_described(params, expected):
    text, _ = render(describe(manifest(spec("text.features", "first_use_share", **params)), config()), load_references())
    assert expected in text


def test_write_methods_writes_the_text_and_only_the_cited_entries(tmp_path):
    methods, bib = write_methods(manifest(spec("turns.transitions", "fto_s")), config(), tmp_path)
    assert "Heldner & Edlund, 2010" in methods.read_text(encoding="utf-8")
    assert bib.read_text(encoding="utf-8").count("@") == 1


def test_a_corrected_transcript_is_said_right_after_how_speech_was_transcribed():
    ran = manifest(spec("text.asr", "n_words", "whisperx", "3.4"), spec("text.features", "mlu_words"))
    text, _ = render(describe(ran, config(), corrected=(1, 2)), load_references())
    assert "removed as cross-talk. For 1 of the 2 recordings, the recognised transcript was then corrected by hand" in text
    text, _ = render(describe(ran, config(), corrected=(2, 2)), load_references())
    assert "For each recording, the recognised transcript was then corrected by hand" in text
    for corrected in ((0, 2), None):
        text, _ = render(describe(ran, config(), corrected=corrected), load_references())
        assert "corrected by hand" not in text
    text, _ = render(describe(manifest(spec("text.features", "mlu_words")), config(), corrected=(1, 1)), load_references())
    assert "corrected by hand" not in text


def test_a_shared_microphone_is_described_only_when_one_was_diarized():
    own = render(describe(manifest(spec("text.diarize", "n_shared_tracks_diarized"), spec("text.asr", "n_words", "whisperx", "3.8")), config()), load_references())[0]
    assert "diarized" not in own and "own track" in own
    shared = manifest(
        spec("text.diarize", "n_voices_found", "pyannote", "4.0.7", model="pyannote/speaker-diarization-community-1"),
        spec("text.asr", "n_words", "whisperx", "3.8"),
    )
    text, used = render(describe(shared, config(text={"diarization": "shared"})), load_references())
    assert "pyannote.audio 4.0.7 (Bredin, 2023)" in text and "community-1 pipeline" in text
    assert "The shared microphone was transcribed" in text and "cross-talk" not in text
    assert "bredin2023" in used
    assert "set to the number of participants" in text


def test_nemotron_is_described_as_counting_the_voices_itself():
    shared = manifest(spec("text.diarize", "n_voices_found", "nemotron", "5.21.0", model="nvidia/Nemotron-3-Diarization"))
    text, used = render(describe(shared, config(text={"diarization": "shared"})), load_references())
    assert "Nemotron 3 Diarization (Medennikov et al., 2026)" in text and "transformers 5.21.0" in text
    assert "counts the voices itself; as many voices as there were participants were kept" in text
    assert "medennikov2026" in used and "bredin2023" not in used
    extra = manifest(spec("text.diarize", "n_voices_found", "nemotron", "5.21.0", model="m", extra_voices=1))
    text, _ = render(describe(extra, config(text={"diarization": "shared", "extra_voices": 1})), load_references())
    assert "and up to 1 more were kept" in text and "one further speaker" in text


def test_qwen3_is_described_with_its_pieces_and_aligner():
    own = manifest(spec("text.asr", "n_words", "qwen3", "5.21.0", asr_model="Qwen/Qwen3-ASR-1.7B-hf"))
    text, used = render(describe(own, config()), load_references())
    assert "Qwen3-ASR (Shi et al., 2026) with the Qwen/Qwen3-ASR-1.7B-hf model through transformers 5.21.0" in text
    assert "pieces of at most 30 s" in text and "Qwen3-ForcedAligner" in text and "shi2026" in used
    untimed, _ = render(describe(own, config(text={"word_timestamps": False})), load_references())
    assert "each stretch of speech the Silero voice activity detector found" in untimed and "ForcedAligner" not in untimed


def test_voices_besides_the_participants_are_described_as_one_further_speaker():
    shared = manifest(spec("text.diarize", "n_voices_found", "pyannote", "4.0.7", model="m", extra_voices=1))
    text, _ = render(describe(shared, config(text={"diarization": "shared"})), load_references())
    assert "allowing up to 1 voice besides the participants'" in text and "one further speaker" in text
    assert "set to the number of participants" not in text


def test_the_face_backend_that_ran_is_the_one_named():
    specs = manifest(
        spec("face.au", "au12", "openface", "2.2.0"), spec("face.au", "face_yaw_deg", "openface", "2.2.0"),
        face_check(spec("face.au_check", "au12_agreement", "pyfeat", "2.1.5", model=None, check_backend="pyfeat", check_model="v1"), "openface"),
    )
    text, used = render(describe(specs, config(face={"backend": "openface", "check_backend": "pyfeat"})), load_references())
    assert "OpenFace 2.2.0" in text and "Py-Feat" in text.split("As a check")[1]
    assert "Py-Feat (Cheong et al., 2023) was run on the same faces" in text and "agreement with OpenFace" in text
    assert {"baltrusaitis2018", "cheong2023"} <= set(used)


@pytest.mark.parametrize(
    ("video", "expected"),
    [
        ({}, "constant frame rate, the one it was recorded at"),
        ({"fps": 15}, "constant 15 frames per second"),
        ({"normalise": False}, "read as recorded"),
    ],
)
def test_how_the_videos_were_prepared_is_described(video, expected):
    text, _ = render(describe(manifest(spec("prep.video", "n_videos")), config(video=video)), load_references())
    assert expected in text


def test_coding_only_some_people_and_other_voices_as_context_is_said():
    judged = manifest(spec(
        "coding.judge", "n_units_judged", "ollama", "qwen3:14b@abc", codebook="acts", codebook_unit="utterance",
        provider="ollama", n_samples=1, context_units=5, coded_roles=["child"],
    ))
    shared = config(text={"diarization": "shared", "extra_voices": 1})
    text, _ = render(describe(judged, shared), load_references())
    assert "Only the units of the child were coded" in text
    assert "Lines in other voices were shown in place as context" in text
    text, _ = render(describe(judged, config()), load_references())
    assert "other voices" not in text


def test_what_the_model_was_shown_and_each_version_are_said():
    common = dict(codebook="acts", codebook_unit="utterance", provider="ollama", n_samples=5, context_units=5, temperature=0.3)
    judged = manifest(
        spec("coding.judge", "n_units_judged", "ollama", "qwen3:8b@abc", show=["timing"], judge=None, **common),
        spec("coding.judge.words", "n_units_judged_words", "ollama", "qwen3:8b@abc", show=[], judge="words", **common),
        spec(
            "coding.judge.voice", "n_units_judged_voice", "ollama", "qwen3:8b@abc", show=["timing", "pitch", "rate"],
            judge="voice", **{**common, "n_samples": 3},
        ),
    )
    text, _ = render(describe(judged, config()), load_references())
    assert "the speaker letter, the words, its start on the recording's clock and its length, and the pause or overlap before it." in text
    assert "a version named words" in text and "the speaker letter and the words only." in text
    assert "a version named voice" in text and "before it, and its pitch and speech rate relative to the median of that speaker's lines" in text
    assert "lines (answers per unit 3)." in text
    assert text.index("Each utterance was coded") < text.index("a version named voice") < text.index("a version named words")


def test_names_only_notes_examples_reasons_reasoning_and_frames_are_said_and_a_version_says_only_its_own():
    common = dict(codebook="acts", codebook_unit="utterance", provider="ollama", n_samples=1, context_units=5, temperature=0.3)
    told = dict(notes="A is the mother.", n_examples=6, reasons=True, think=False)
    judged = manifest(
        spec("coding.judge", "n_units_judged", "ollama", "qwen3:8b@abc", show=["timing"], judge=None, names_only=True, **told, **common),
        spec(
            "coding.judge.seen", "n_units_judged_seen", "ollama", "qwen3-vl:8b-instruct@abc", show=["timing", "frames"],
            judge="seen", batch_size=1, **told, **common,
        ),
    )
    shared = config(coding={"llm": {"notes": "A is the mother.", "reasons": True, "think": False}, "judges": {"seen": {"show": ["timing", "frames"]}}})
    text, _ = render(describe(judged, shared), load_references())
    assert 'given only the names of the codes and the 5 preceding lines' in text
    assert 'The prompt also held this note from the researchers: "A is the mother."' in text
    assert "It showed six units people had coded in other recordings as examples, none from the recording being coded." in text
    assert "asked to name in a few words what each code rested on" in text and "reasoning before answering was turned off" in text
    assert "each unit to code came with three video frames near its start, middle and end, one unit per request" in text
    # the version shares the note, reasons and reasoning with the main coding, so they are said once
    assert text.count("A is the mother.") == 1 and text.count("turned off") == 1
    assert "five units per recording that the model was sure of were drawn at random for a person to check" in text
    unchecked = config(coding={"llm": {"review_random": 0}})
    assert "drawn at random" not in render(describe(judged, unchecked), load_references())[0]


def test_measures_defined_for_the_study_are_listed_only_when_there_are_some():
    ran = manifest(spec("pose.kinematics", "hand_distance"))
    defined = config(kinematics={"measures": [
        {"name": "hand_to_head", "person": "parent", "joints": ["left_wrist"], "to_person": "child", "to_joints": ["nose"]},
    ]})
    text, _ = render(describe(ran, defined), load_references())
    assert "hand_to_head: Distance from parent's left_wrist to child's nose" in text
    assert "below" not in text
    text, _ = render(describe(ran, config()), load_references())
    assert "defined for this study" not in text


def test_time_below_a_measure_is_described_with_its_threshold_and_unit():
    ran = manifest(spec("pose.kinematics", "hand_distance"))
    defined = config(kinematics={"measures": [
        {"name": "near", "person": "parent", "joints": ["nose"], "to_person": "child", "to_joints": ["nose"], "below": 300},
        {"name": "closing", "person": "parent", "joints": ["nose"], "to_person": "child", "to_joints": ["nose"], "method": "approach_speed", "below": -20},
    ]})
    text, _ = render(describe(ran, defined), load_references())
    assert "share of the measured frames with near below 300 px and closing below -20 px/s was computed" in text


def test_gesture_kinematics_name_the_tier_and_both_thresholds_with_their_sources():
    ran = manifest(FeatureSpec(
        name="gesture_left_peak_speed", description="", unit="px/s", scale=Scale.EVENT, group="pose",
        extractor="pose.gestures", extractor_version="0.1.0",
    ))
    gestures = config(kinematics={"gestures": {"tier": "gesture", "still_speed": 12, "peak_prominence": 40}})
    text, used = render(describe(ran, gestures), load_references())
    assert "coded on the gesture tier" in text and "at least 40 px/s" in text and "slower than 12 px/s" in text
    assert "eight cells of the periphery" in text and "both wrists" not in text
    both = config(kinematics={"gestures": {"tier": "gesture", "still_speed": 12, "peak_prominence": 40, "holds": "both_hands"}})
    text, _ = render(describe(ran, both), load_references())
    assert "both wrists and both elbows moved slower than 12 px/s, counted once per gesture" in text
    assert {"trujillo2019", "mcneill1992", "pouw2021", "savitzky1964"} <= set(used)
    assert "University of Chicago Press." in text


def test_voice_hints_are_said_to_feed_the_suggestion_only_when_set():
    shared = manifest(spec("text.diarize", "n_voices_found", "pyannote", "4.0.7", model="m"))
    hinted = config(
        project={"name": "t", "raw_dir": "raw", "output_dir": "out", "roles": ["mother", "child"]},
        text={"diarization": "shared"},
        identity={"voice_hints": [{"says": "mommy,", "role": "child"}], "pitch_order": ["mother", "child"]},
    )
    text, _ = render(describe(shared, hinted), load_references())
    assert "phrases set for this study as marking a speaker's role and on the expected order" in text
    assert "at least 40 Hz" in text
    text, _ = render(describe(shared, config(text={"diarization": "shared"})), load_references())
    assert "phrases set for this study" not in text


def test_gaze_names_the_model_its_tuning_and_the_things_looked_for_or_the_seats():
    point = spec("gaze.target", "looks_at", "gazelle", "1.0.0", model="gazelle_dinov2_vitl14_inout_childplay", in_frame_cut=0.5)
    text, used = render(describe(manifest(point), config(objects={"names": ["bottle", "book"]})), load_references())
    assert {"ryan2025", "tafasca2023", "carion2025"} <= set(used) and "outline" in text
    assert "## Gaze" in text and "bottle, book" in text and "at least 0.5" in text and "less than 0.2 s" in text
    every_frame, _ = render(describe(manifest(point), config(gaze={"min_look_s": 0})), load_references())
    assert "less than" not in every_frame and "Each run of frames with the same target" in every_frame
    plain, used = render(describe(manifest(spec("gaze.target", "looks_at", "gazelle", "1.0.0", model="gazelle_dinov2_vitb14_inout", in_frame_cut=0.5)), config()), load_references())
    assert "tafasca2023" not in used and "liu2024" not in used
    room = {"cameras": {"front": {"at": [0, 0], "height": 100, "facing": 0}}, "people": {"parent": {"at": [-50, 100], "eyes": 110}}}
    setup = {"cameras": {"front": {"gaze": ["parent", "child"]}}, "room": room}
    angled = manifest(spec("gaze.target", "looks_at", "angles", "1.0"))
    text, used = render(describe(angled, config(setup=setup, gaze={"backend": "angles", "tolerance_deg": 20})), load_references())
    assert "head pose" in text and "within 20°" in text and "measured in the room" in text and not used
    text, _ = render(describe(angled, config(setup={**setup, "room": {}}, gaze={"backend": "angles", "tolerance_deg": 20})), load_references())
    assert "measured in the room" not in text and "frames labelled by hand" in text
    assert "joint attention" not in text


def test_joint_attention_is_described_with_the_things_it_was_read_on():
    point = spec("gaze.target", "looks_at", "gazelle", "1.0.0", model="m", in_frame_cut=0.5, things=["bottle", "book"])
    text, _ = render(describe(manifest(point), config(objects={"names": ["bottle", "book"]})), load_references())
    assert "each other at the same moment, and joint attention when two people looked at the same named object (bottle, book)" in text
    assert "began first and the delay before the other joined" in text


def test_name_suggestions_are_described_only_when_set_and_the_picture_model_only_when_described():
    ran = manifest(spec("pose.keypoints", "detection_rate", "yolo", "8.0"))
    text, _ = render(describe(ran, config()), load_references())
    assert "a researcher marked each participant" in text and "most in view" not in text
    suggested = config(pose={"suggest_names": True})
    text, _ = render(describe(ran, suggested), load_references())
    assert "head motion" in text and "the person most in view and largest" in text and "vision-language model" not in text
    looked = config(pose={"suggest_names": True}, qc={"look": {"model": "qwen3-vl:8b-instruct", "people": {"parent": "an adult"}}})
    text, _ = render(describe(ran, looked), load_references())
    assert "vision-language model (qwen3-vl:8b-instruct)" in text and "up to 5 frames" in text


def test_an_area_to_ignore_is_said_only_when_the_setup_has_one():
    ran = manifest(spec("pose.keypoints", "detection_rate", "yolo", "8.0"))
    cameras = {"room": {"body": ["parent"]}}
    text, _ = render(describe(ran, config(setup={"cameras": cameras})), load_references())
    assert "such as a mirror" not in text
    text, _ = render(describe(ran, config(setup={"cameras": cameras, "ignore": {"room": [[0.75, 0, 1, 0.5]]}})), load_references())
    assert "Regions of the picture marked by a researcher as showing no participant, such as a mirror, were excluded" in text
    assert "in more than half of its frames was not assigned to anyone" in text


def test_recordings_run_under_settings_of_their_own_are_named():
    from macaw.qc.boilerplate import settings_by_recording

    def specs(floor, note):
        return {
            "f0_hz": spec("prosody.frame", "f0_hz", f0_min_hz=floor),
            "voiced": spec("prosody.frame", "voiced", f0_min_hz=floor),
            "share_unread_answers_k1": spec("coding.rate.k1", "share_unread_answers_k1", notes=note),
        }

    by_recording = {rid: specs(floor, f"note {rid}") for rid, floor in (("a", 75), ("b", 100), ("c", 75), ("d", 75))}
    said = settings_by_recording(by_recording)
    assert said == (
        "Some recordings were processed under settings of their own: for coding.rate.k1, notes took 4 different values; "
        "for prosody.frame, f0_min_hz was 75 for a, c and d, and 100 for b."
    )
    assert settings_by_recording({rid: specs(75, "same") for rid in "abc"}) == ""
    sections = describe(manifest(spec("prosody.frame", "f0_hz", "parselmouth", "0.4.7")), config(), own=said)
    assert sections["Settings of individual recordings"] == [said]


def test_scoring_the_faces_speaking_is_described_with_its_model_and_its_data():
    text, used = render(describe(manifest(spec("face.speaking", "speaking_score", "light_asd", "AVA-ActiveSpeaker")), config()), load_references())
    assert "Light-ASD (Liao et al., 2023)" in text and "AVA-ActiveSpeaker (Roth et al., 2020)" in text
    assert {"liao2023", "roth2020"} <= set(used)


def test_voices_are_said_to_be_named_by_the_faces_speaking_where_that_ran(monkeypatch):
    shared = manifest(spec("text.diarize", "n_voices_found", "pyannote", "4.0.7", model="m"))
    monkeypatch.setattr(boilerplate, "_naming_signal", lambda config: "how much their face was the one speaking")
    text, _ = render(describe(shared, config(text={"diarization": "shared"})), load_references())
    assert "own microphones or how much their face was the one speaking" in text and "mouth movement" not in text


def test_lines_changed_without_listening_are_described_by_what_they_went_on(monkeypatch):
    from macaw.extractors.audio.content.line_speakers import FACES, MOUTH

    shared = manifest(spec("text.diarize", "n_voices_found", "pyannote", "4.0.7", model="m"))
    for kinds, said, unsaid in (({FACES}, "from the faces, lines in which", "from mouth movement"), ({MOUTH, FACES}, "from mouth movement", "x" * 9)):
        monkeypatch.setattr(boilerplate, "lines_reassigned", lambda config, kinds=kinds: (1, 5, 3, kinds))
        text, _ = render(describe(shared, config(text={"diarization": "shared"})), load_references())
        assert "3 of them without listening" in text and said in text and unsaid not in text


def test_the_objects_are_described_once_where_gaze_and_hands_both_read_them():
    point = spec("gaze.target", "looks_at", "gazelle", "1.0.0", model="m", in_frame_cut=0.5)
    touch = spec("objects.touch", "left_hand_on_ball")
    settings = config(objects={"names": ["ball"], "touch_px": 12, "review": "flagged"})
    text, used = render(describe(manifest(point, touch), settings), load_references())
    assert text.count("Objects named ball were located by name") == 1 and "## Objects" in text and "within 12 px" in text
    assert "A person checked the starting points in doubt" in text and "carion2025" in used and "liu2024" not in used
    alone, _ = render(describe(manifest(touch), settings), load_references())
    assert alone.count("Objects named ball were located by name") == 1


def test_the_objects_are_described_once_in_the_first_paragraph_that_uses_them():
    from macaw.qc.boilerplate import _followed_things

    cfg = config(objects={"names": ["ball"], "touch_px": 12})
    sections = describe(manifest(spec("objects.position", "ball_front_x"), spec("objects.touch", "left_hand_on_ball")), cfg)
    text = " ".join(" ".join(paragraphs) for paragraphs in sections.values())
    assert text.count(_followed_things(cfg)) == 1
    assert text.index(_followed_things(cfg)) < text.index("within 12 px") < text.index("centroid")


def test_the_objects_are_told_with_the_open_models_where_sam3_gave_way():
    cfg = config(objects={"names": ["ball"], "finder_model": "facebook/sam3"})
    gave_way = spec("objects.position", "ball_front_x", names=["ball"], finder="llmdet", tracker="sam2")
    text = " ".join(" ".join(paragraphs) for paragraphs in describe(manifest(gave_way), cfg).values())
    assert "LLMDet [fu2025] (iSEE-Laboratory/llmdet_base), an open-vocabulary detector built on Grounding DINO [liu2024]" in text
    assert "SAM 2.1 [ravi2024] (facebook/sam2.1-hiera-base-plus)" in text
    assert "carion2025" not in text
    kept = spec("objects.position", "ball_front_x", names=["ball"], finder="sam3", tracker="sam3")
    text = " ".join(" ".join(paragraphs) for paragraphs in describe(manifest(kept), cfg).values())
    assert "SAM 3 [carion2025] (facebook/sam3)" in text and "ravi2024" not in text


@pytest.mark.parametrize(
    ("by_role", "expected"),
    [({}, "outside the frame were set to missing."), ({"child": 0.15}, "kept from a confidence of 0.15 for the child instead.")],
)
def test_a_cut_of_a_roles_own_is_described(by_role, expected):
    specs = manifest(spec("pose.detect", "n_videos_read", "yolo", "8.3"))
    text, _ = render(describe(specs, config(pose={"backend": "yolo", "min_confidence_by_role": by_role})), load_references())
    assert expected in text


@pytest.mark.parametrize(("backend", "sized"), [("yolo", True), ("mediapipe", False)])
def test_the_input_size_is_named_only_for_a_backend_that_takes_it(backend, sized):
    specs = manifest(spec("pose.detect", "n_videos_read", backend, "1.0"))
    text, _ = render(describe(specs, config(pose={"backend": backend})), load_references())
    assert ("at an input size of 1280 px" in text) is sized


def test_vitpose_names_its_model_and_person_detector():
    specs = manifest(spec("pose.detect", "n_videos_read", "vitpose", "5.21.0"))
    text, used = render(describe(specs, config(pose={"backend": "vitpose"})), load_references())
    assert "ViTPose+ (vitpose-plus-base) (Xu et al., 2022) through transformers 5.21.0" in text
    assert "RT-DETR detector" in text and {"xu2022", "zhao2023"} <= set(used)


def test_the_preparation_says_how_sound_was_kept_and_aligns_only_several_devices():
    shared = boilerplate._prep(config(text={"diarization": "shared"}), None, [])
    assert "the shared microphone's sound" in shared and "aligned" not in shared
    own = boilerplate._prep(config(setup={"name": "main", "microphones": {"a": {"hears": ["parent"]}, "b": {"hears": ["child"]}}}), None, [])
    assert "each participant's audio" in own and "Devices were aligned" in own


def test_the_methods_say_which_faces_the_blinks_were_not_read_from():
    said = boilerplate._movement(config(), None, [])
    assert "tilted more than 15°" in said and "narrower than 70% of the person's usual width" in said


def test_the_methods_say_how_much_was_cut_out_and_that_it_counts_as_missing():
    specs = manifest(spec("prep.media", "n_media"))
    cut = {"recordings": 4, "cut_s": [12.04, 30.0], "names": {"cut", "sibling"}}
    text, _ = render(describe(specs, config(), cut=cut), load_references())
    assert "In two of the four recordings, stretches marked cut and sibling were cut out of the analysis by hand (42 s in all, 12.0 to 30.0 s per recording)" in text
    assert "treated as missing rather than as silence" in text and "looked for again by name" not in text and "rating" not in text
    assert "told how many minutes were kept" in boilerplate._cut(cut, config(), rated=True)
    one = {"recordings": 1, "cut_s": [5.0], "names": set()}
    text, _ = render(describe(manifest(spec("prep.media", "n_media")), config(objects={"names": ["ball"]}), cut=one), load_references())
    # the objects named were not followed in this run
    assert "In the recording, stretches were cut out of the analysis by hand (5 s)" in text and "looked for again" not in text
    # objects.track writes no rows of its own, so the objects followed show in the steps that read them
    followed = manifest(spec("prep.media", "n_media"), spec("objects.position", "object_x"))
    text, _ = render(describe(followed, config(objects={"names": ["ball"]}), cut=one), load_references())
    assert "looked for again by name in each part kept" in text
    assert "looked for again by name in each part kept in which it had no start" in boilerplate._cut(one, config(), rated=False, followed=True)
    text, _ = render(describe(specs, config(), cut={"recordings": 4, "cut_s": [], "names": set()}), load_references())
    assert "cut out of the analysis" not in text
    assert "told apart on the whole of its sound" not in boilerplate._cut(one, config(), rated=False)
    assert "those that spoke longest outside the cuts" in boilerplate._cut(one, config(), rated=False, diarizer="nemotron")
    told = boilerplate._cut(one, config(), rated=False, diarizer="pyannote")
    assert "longest outside the cuts, the diarizer having been allowed one voice more than otherwise." in told
    # allowed a voice more once something is cut out, pyannote can divide the voices otherwise than with nothing cut
    assert "did not change them" not in told and "including the stretches cut out" in told
    assert "so that cutting a stretch out did not change them" in boilerplate._cut(one, config(), rated=False, diarizer="nemotron")


def test_the_recordings_cut_are_counted_from_their_preparation(tmp_path, monkeypatch):
    from macaw.config.loader import resolve_config, scaffold_project_config
    from macaw.extractors import prep as prep_module
    from macaw.extractors.prep import PrepInfo
    from macaw.interface import project_file
    from setup_helpers import put

    for rid in ("003", "004", "005"):
        put(tmp_path / "raw", rid, "room_mic", "a.wav")
    path = tmp_path / "project.yaml"
    scaffold_project_config(path, name="demo", raw_dir=tmp_path / "raw", output_dir=tmp_path / "out", roles=("parent", "child"))
    project_file.save_for_recording(path, "003", {"segment.cut_marks": ["cut"]})
    (tmp_path / "marks.csv").write_text("recording,mark,start_s,end_s\n003,cut,2,4\n003,cut,9,9\n003,laughed,5,6\n", encoding="utf-8")
    cuts = {"003": [[2.0, 4.0]], "004": []}

    def load(config, rid):
        if rid not in cuts:
            raise prep_module.UnreadableMediaError(f"{rid} is not prepared")
        return PrepInfo(recording_id=rid, t_origin_s=0.0, duration_s=60.0, sample_rate=16000, cuts=cuts[rid], root=tmp_path)

    monkeypatch.setattr(prep_module, "load_prep", load)
    found = boilerplate.recordings_cut(path, resolve_config(path))
    assert found == {"recordings": 2, "cut_s": [2.0], "names": {"cut"}}


def test_praat_is_cited_by_the_version_the_steps_ran_and_its_year(tmp_path):
    ran = manifest(spec("prosody.voice_report", "jitter_local", "parselmouth", "0.4.7", software=praat("6.4.13", "10 June 2024")))
    methods, bib = write_methods(ran, config(), tmp_path)
    text = methods.read_text(encoding="utf-8")
    assert "Praat 6.4.13 through Parselmouth 0.4.7 (Boersma & Weenink, 2024; Jadoul et al., 2018)" in text
    assert "Boersma, P., & Weenink, D. (2024). Praat: doing phonetics by computer (Version 6.4.13). Computer program." in text
    assert "version = {6.4.13}" in bib.read_text(encoding="utf-8")


def test_steps_that_ran_different_praat_versions_each_cite_their_own(tmp_path):
    ran = manifest(
        spec("prosody.frame", "f0_hz", "parselmouth", "0.4.5", software=praat("6.0.43", "8 September 2018")),
        spec("prosody.voice_report", "jitter_local", "parselmouth", "0.5.0", software=praat("6.4.13", "10 June 2024")),
    )
    methods, bib = write_methods(ran, config(), tmp_path)
    text = methods.read_text(encoding="utf-8")
    assert "Praat 6.0.43 through Parselmouth 0.4.5 (Boersma & Weenink, 2018; Jadoul et al., 2018)" in text
    assert "Praat 6.4.13 through Parselmouth 0.5.0 (Boersma & Weenink, 2024; Jadoul et al., 2018)" in text
    assert "(2018). Praat: doing phonetics by computer (Version 6.0.43)." in text
    assert "(2024). Praat: doing phonetics by computer (Version 6.4.13)." in text
    entries = bib.read_text(encoding="utf-8")
    assert "@misc{boersma_praat_6_0_43," in entries and "@misc{boersma_praat_6_4_13," in entries
    assert "@misc{boersma_praat," not in entries


def test_a_step_that_wrote_no_praat_date_takes_it_from_the_same_parselmouth_installed_here(tmp_path):
    parselmouth = pytest.importorskip("parselmouth")
    year = re.search(r"\d{4}", parselmouth.PRAAT_VERSION_DATE).group(0)
    ran = manifest(spec("prosody.frame", "f0_hz", "parselmouth", parselmouth.VERSION))
    text = write_methods(ran, config(), tmp_path)[0].read_text(encoding="utf-8")
    assert f"Praat {parselmouth.PRAAT_VERSION} through Parselmouth" in text and f"Boersma & Weenink, {year}" in text
    other = manifest(spec("prosody.frame", "f0_hz", "parselmouth", "0.0.1"))
    assert "Boersma & Weenink, n.d." in write_methods(other, config(), tmp_path)[0].read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "weights, expected",
    [
        ("yolov8x-pose.pt", "Ultralytics YOLOv8 (yolov8x-pose.pt) (Jocher et al., 2023), run with the ultralytics package 8.4"),
        ("yolo11x-pose.pt", "Ultralytics YOLO11 (yolo11x-pose.pt) (Jocher & Qiu, 2024), run with the ultralytics package 8.4"),
        ("yolo26x-pose.pt", "Ultralytics YOLO26 (yolo26x-pose.pt) (Jocher et al., 2026), run with the ultralytics package 8.4"),
        ("best.pt", "Ultralytics YOLO (best.pt) (Jocher & Qiu, n.d.), run with the ultralytics package 8.4"),
    ],
)
def test_each_yolo_generation_is_cited_by_its_own_entry(weights, expected):
    ran = manifest(spec("pose.detect", "n_videos_read", "yolo", "8.4"))
    text, _ = render(describe(ran, config(pose={"backend": "yolo", "model": f"models/{weights}"})), load_references())
    assert expected in text


def test_yolo_is_cited_by_the_weights_the_step_ran_rather_than_the_projects_settings_now():
    ran = manifest(spec("pose.detect", "n_videos_read", "yolo", "8.4", model="yolov8x-pose.pt"))
    text, _ = render(describe(ran, config(pose={"backend": "yolo", "model": "models/yolo11x-pose.pt"})), load_references())
    assert "Ultralytics YOLOv8 (yolov8x-pose.pt) (Jocher et al., 2023)" in text and "YOLO11" not in text
    # the version a reference shows is only ever one that ran
    assert "Jocher, G., Chaurasia, A., & Qiu, J. (2023). Ultralytics YOLOv8. Software." in text
