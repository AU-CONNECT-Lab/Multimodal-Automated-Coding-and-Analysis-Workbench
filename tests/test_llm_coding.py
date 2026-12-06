from __future__ import annotations

import codecs
import json
import re
import threading
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml
from llm_helpers import CountingBackend
from typer.testing import CliRunner

from macaw.cli.main import app
from macaw.coding.codebook import Codebook, CodeDefinition, write_codebook
from macaw.coding.llm import backends as backends_module
from macaw.coding.llm import judge as module
from macaw.coding.llm.backends import AnthropicBackend, OllamaBackend, OpenAIBackend, VLLMBackend
from macaw.coding.llm.judge import JudgementExtractor, aggregate_samples, coding_units, sample_labels
from macaw.coding.llm.parsing import parse_annotation_response, parse_rating, repair_json
from macaw.coding.llm.prompts import ABSTAIN, build_annotation_prompt
from macaw.coding.review_queue import apply_review, export_review, read_queue
from macaw.config.hashing import hash_extractor_config
from macaw.config.loader import resolve_config, scaffold_project_config
from macaw.config.schema import CodingSection, LLMSection, TextSection
from macaw.exceptions import BackendNotAvailableError, CodebookError, ConfigError, LLMBackendError, UnreadableMediaError
from macaw.execution.dag import build_dag
from macaw.project.layout import layout_for
from macaw.store.annotations import read_annotations, write_annotations
from macaw.store.schema import ANNOTATION_SCHEMA, LONG_TABLE_SCHEMA, coerce_frame, validate_frame
from setup_helpers import video_file

CODEBOOK = Codebook(
    name="acts",
    unit="utterance",
    codes=[
        CodeDefinition("question", "Asks for information.", criteria=["ends in a question"]),
        CodeDefinition("inform", "Gives information.", positive_examples=["it is red"]),
    ],
)


class Stub:
    """A model server on localhost: labels every unit by a rule, counts requests, can fail first."""

    def __init__(self, label=lambda text: "question" if "?" in text else "inform"):
        self.label = label
        self.requests: list[dict] = []
        self.gets: list[str] = []
        self.fail_first = 0
        self.refused = None  # (code, headers) a failing request is answered with
        self.error = {"error": "busy"}
        self.cut = None  # "all": stopped at max_tokens before any code; "part": after the first one
        self.reason = None  # text -> the reason given with its code
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, code, body, headers=None):
                data = json.dumps(body).encode()
                self.send_response(code)
                for name, value in (headers or {}).items():
                    self.send_header(name, value)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                stub.gets.append(self.path)
                if self.path.endswith("/models"):
                    self._send(200, {"data": [{"id": "tiny"}]})
                elif self.path == "/api/tags":
                    self._send(200, {"models": [{"name": "tiny", "digest": "abcdef1234567890"}]})
                else:
                    self._send(404, {})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                stub.requests.append({"path": self.path, "body": body, "headers": {key.lower(): value for key, value in self.headers.items()}})
                if stub.fail_first:
                    stub.fail_first -= 1
                    code, headers = stub.refused or (503, {})
                    self._send(code, stub.error, headers)
                    return
                user = text_of(body["messages"][-1]["content"])
                labels = [
                    {"id": unit_id, "label": stub.label(text), **({"reason": stub.reason(text)} if stub.reason else {})}
                    for unit_id, text in re.findall(r"^id (u\d+) \|.*?: (.*)$", user, re.MULTILINE)
                ]
                text = json.dumps({"labels": labels})
                if stub.cut:
                    text = "" if stub.cut == "all" else text[: text.index("}") + 1]
                if self.path.endswith("/messages"):
                    content = [{"type": "text", "text": text}] if text else []
                    stop = "max_tokens" if stub.cut else "end_turn"
                    self._send(200, {"model": "claude-x", "content": content, "stop_reason": stop, "usage": {"input_tokens": 5, "output_tokens": 3}})
                else:
                    choice = {"message": {"content": text}, "finish_reason": "length" if stub.cut else "stop"}
                    self._send(200, {"model": "tiny", "choices": [choice], "usage": {"prompt_tokens": 5, "completion_tokens": 3}})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


def text_of(content) -> str:
    """The words of a message, whether sent as a string or as parts beside pictures."""
    return content if isinstance(content, str) else next(part["text"] for part in content if part["type"] == "text")


@pytest.fixture
def stub():
    server = Stub()
    yield server
    server.server.shutdown()


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr(backends_module.time, "sleep", lambda seconds: None)


@pytest.fixture(autouse=True)
def nothing_cut_out(monkeypatch):
    # the stand-in settings have no project to find a recording's preparation in
    monkeypatch.setattr(module, "cuts_of", lambda config, rid: [])


def units(rows):
    frame = pd.DataFrame(rows, columns=["subject_id", "t_start", "t_end", "text"])
    frame["utterance_index"] = frame.groupby("subject_id").cumcount()
    return frame


def transcript_of(rows):
    """load_transcript over these rows, other's only when asked for."""
    frame = units(rows)
    return lambda config, rid, others=False: frame if others else frame[frame["subject_id"] != "other"].reset_index(drop=True)


RECORDING = SimpleNamespace(
    recording_id="r1",
    subjects=[SimpleNamespace(subject_id="mother"), SimpleNamespace(subject_id="child")],
    entities=lambda: {"group_id": "1", "session_id": None, "task": None, "run": None},
)
# each person on a microphone of their own, so the lines time themselves
PER_TRACK = SimpleNamespace(text=TextSection())
TALK = [("mother", 0.0, 2.0, "where is it?"), ("child", 1.5, 3.0, "it is red"), ("mother", 4.0, 5.0, "ok")]
# a researcher's question between them, as text.asr gives it when others take turns
WITH_OTHER = [
    ("mother", 0.0, 2.0, "where is it?"), ("other", 2.5, 3.5, "do you know?"),
    ("child", 4.0, 5.0, "it is red"), ("mother", 6.0, 7.0, "ok"),
]


class TestRepair:
    def test_fenced_and_wrapped_in_prose(self):
        text = 'Sure! Here:\n```json\n{"labels": [{"id": "u0", "label": "inform"}]}\n```\nHope that helps.'
        assert json.loads(repair_json(text)) == {"labels": [{"id": "u0", "label": "inform"}]}

    def test_trailing_remark_after_the_object(self):
        assert json.loads(repair_json('{"a": [1, 2]} and that is all {not json}')) == {"a": [1, 2]}

    def test_truncated_answer_keeps_the_complete_items(self):
        text = '{"labels": [{"id": "u0", "label": "inform"}, {"id": "u1", "lab'
        assert json.loads(repair_json(text)) == {"labels": [{"id": "u0", "label": "inform"}]}

    def test_thinking_before_the_answer_is_dropped(self):
        text = '<think>maybe {"labels": []} or not</think>\n{"labels": [{"id": "u0", "label": "inform"}]}'
        assert json.loads(repair_json(text))["labels"] == [{"id": "u0", "label": "inform"}]

    def test_brackets_in_the_prose_before_the_answer_are_passed_over(self):
        text = 'Labels for the units [u0 to u1]:\n[{"id": "u0", "label": "inform"}]'
        assert json.loads(repair_json(text)) == [{"id": "u0", "label": "inform"}]
        assert parse_rating('Based on [line 12] and [line 14]: {"evidence": [], "score": 4}', 1, 5)[0] == 4
        cut = 'See [line 3]. {"labels": [{"id": "u0", "label": "inform"}, {"id": "u1", "lab'
        assert json.loads(repair_json(cut)) == {"labels": [{"id": "u0", "label": "inform"}]}

    def test_braces_inside_strings_do_not_count(self):
        assert json.loads(repair_json('{"id": "u}0", "label": "a{b"} trailing')) == {"id": "u}0", "label": "a{b"}


class TestParse:
    def test_missing_unknown_and_unreadable_answers_give_no_label_and_say_why(self):
        from macaw.coding.llm.parsing import NO_ANSWER_FOR_UNIT, NOT_A_CODE, UNREADABLE

        text = '{"labels": [{"id": "u0", "label": "Question"}, {"id": "u1", "label": "joke"}, {"id": "u3", "label": "abstain"}]}'
        parsed = parse_annotation_response(text, CODEBOOK, ["u0", "u1", "u2", "u3"])
        assert parsed["label"].tolist()[0] == "question" and parsed["label"].iloc[1:3].isna().all() and parsed["label"].iloc[3] == ABSTAIN
        assert parsed["problem"].tolist() == ["", NOT_A_CODE, NO_ANSWER_FOR_UNIT, ""]
        assert parsed["given"].tolist() == ["Question", "joke", "", "abstain"]
        unread = parse_annotation_response("no json here", CODEBOOK, ["u0"])
        assert unread["label"].isna().all() and unread["problem"].tolist() == [UNREADABLE]
        # without abstaining allowed, saying so is a label outside the codebook
        assert parse_annotation_response(text, CODEBOOK, ["u3"], allow_abstain=False)["problem"].tolist() == [NOT_A_CODE]

    def test_a_bare_list_is_read_too(self):
        parsed = parse_annotation_response('[{"id": "u0", "label": "inform"}]', CODEBOOK, ["u0"])
        assert parsed["label"].tolist() == ["inform"]

    def test_ids_not_asked_for_are_ignored(self):
        parsed = parse_annotation_response('{"labels": [{"id": "u9", "label": "inform"}]}', CODEBOOK, ["u0"])
        assert parsed["unit_id"].tolist() == ["u0"]


class TestUnitsAndPrompt:
    def test_units_get_letters_times_and_the_gap_before(self, monkeypatch):
        monkeypatch.setattr(module, "load_transcript", transcript_of(TALK))
        found = coding_units(PER_TRACK, RECORDING, "utterance")
        assert found["speaker"].tolist() == ["A", "B", "A"]
        assert found["unit_id"].tolist() == ["u0", "u1", "u2"]
        assert pd.isna(found["gap_before"].iloc[0])
        assert found["gap_before"].iloc[1:].round(2).tolist() == [-0.5, 1.0]

    def test_the_prompt_names_letters_not_subject_ids_and_marks_context(self, monkeypatch):
        monkeypatch.setattr(module, "load_transcript", transcript_of(TALK))
        found = coding_units(PER_TRACK, RECORDING, "utterance")
        system, user = build_annotation_prompt(CODEBOOK, found.iloc[1:], found.iloc[:1])
        assert "## question" in system and "ends in a question" in system and '"abstain"' in system
        assert "mother" not in user and "child" not in user
        assert user.index("context only") < user.index("Units to code:") < user.index("id u1 |")
        assert "id u0 |" not in user
        assert "overlaps the talk before by 0.5 s" in user
        assert "context |" not in user and "researcher" not in system

    def test_a_stretch_cut_out_gives_no_pause_and_no_context_across_it(self, monkeypatch):
        from llm_helpers import CountingBackend

        monkeypatch.setattr(module, "load_transcript", transcript_of(TALK))
        monkeypatch.setattr(module, "cuts_of", lambda config, rid: [[3.2, 3.8]])
        found = coding_units(PER_TRACK, RECORDING, "utterance")
        assert found["after_cut"].tolist() == [False, False, True] and pd.isna(found["gap_before"].iloc[2])
        _, user = build_annotation_prompt(CODEBOOK, found.iloc[2:], None)
        assert "at 4.0 s, lasts 1.0 s, follows a stretch cut out of the recording" in user
        backend = CountingBackend(label_by_text_and_seed)
        sample_labels(found, CODEBOOK, backend, LLMSection(model="tiny", n_samples=1, batch_size=1, context_units=5))
        before_cut, after_cut = (next(user for user, _ in backend.calls if f"id {unit} |" in user) for unit in ("u1", "u2"))
        assert "Earlier in the conversation" in before_cut and "Earlier in the conversation" not in after_cut

    def test_other_voices_and_people_not_coded_are_lines_without_an_id(self, monkeypatch):
        monkeypatch.setattr(module, "load_transcript", transcript_of(WITH_OTHER))
        found = coding_units(PER_TRACK, RECORDING, "utterance", ["child"])
        assert found["speaker"].tolist() == ["A", "other", "B", "A"]
        assert found["unit_id"].isna().tolist() == [True, True, False, True]
        assert found["unit_id"].iloc[2] == "u0"
        # the pause before the child's answer is after the researcher's question, not the mother's
        assert found["gap_before"].iloc[2] == pytest.approx(0.5)

    def test_lines_not_coded_sit_in_place_between_the_units(self, monkeypatch):
        monkeypatch.setattr(module, "load_transcript", transcript_of(WITH_OTHER))
        found = coding_units(PER_TRACK, RECORDING, "utterance", ["mother"])
        system, user = build_annotation_prompt(CODEBOOK, found, None)
        assert "The speaker other is someone besides the people recorded" in system
        assert "lines marked context in between" in user
        order = [user.index(text) for text in ("id u0 |", "context | speaker other", "context | speaker B", "id u1 |")]
        assert order == sorted(order)


class TestAggregate:
    def samples(self, answers):
        return pd.DataFrame(
            [(unit_id, sample, label) for unit_id, labels in answers.items() for sample, label in enumerate(labels)],
            columns=["unit_id", "sample", "label"],
        )

    def test_majority_tie_and_abstention(self):
        found = pd.DataFrame({"unit_id": ["u0", "u1", "u2", "u3"]})
        samples = self.samples({
            "u0": ["inform"] * 4 + ["question"],
            "u1": ["inform"] * 3 + ["question"] * 2,
            "u2": ["inform", "inform", "question", "question", ABSTAIN],
            "u3": [ABSTAIN] * 3 + ["inform"] * 2,
        })
        out = aggregate_samples(found, samples, LLMSection(n_samples=5)).set_index("unit_id")
        assert out.loc["u0", "label"] == "inform" and out.loc["u0", "confidence"] == 0.8 and not out.loc["u0", "needs_review"]
        assert out.loc["u1", "confidence"] == 0.6 and out.loc["u1", "needs_review"]
        assert pd.isna(out.loc["u2", "label"]) and not out.loc["u2", "abstained"] and out.loc["u2", "needs_review"]
        assert pd.isna(out.loc["u3", "label"]) and out.loc["u3", "abstained"] and out.loc["u3", "needs_review"]

    def test_an_answer_that_gave_no_code_has_no_vote_and_none_at_all_goes_to_review(self):
        found = pd.DataFrame({"unit_id": ["u0", "u1", "u2"]})
        samples = self.samples({"u0": ["inform", None, None], "u1": [None, None, None], "u2": [ABSTAIN, ABSTAIN, None]})
        out = aggregate_samples(found, samples, LLMSection(n_samples=3)).set_index("unit_id")
        assert out.loc["u0", "label"] == "inform" and out.loc["u0", "confidence"] == pytest.approx(1 / 3) and out.loc["u0", "needs_review"]
        assert pd.isna(out.loc["u1", "label"]) and not out.loc["u1", "abstained"] and out.loc["u1", "needs_review"]
        assert out.loc["u1", "confidence"] == 0.0
        assert out.loc["u2", "abstained"]

    def test_one_sample_measures_no_confidence(self):
        found = pd.DataFrame({"unit_id": ["u0", "u1"]})
        out = aggregate_samples(found, self.samples({"u0": ["inform"], "u1": [ABSTAIN]}), LLMSection(n_samples=1))
        assert out["confidence"].isna().all()
        assert out["needs_review"].tolist() == [False, True]


class TestBackends:
    def test_openai_compatible_request_carries_model_seed_and_json_mode(self, stub):
        backend = VLLMBackend(LLMSection(provider="vllm", model="tiny", base_url=f"{stub.url}/v1"))
        backend.check_available()
        response = backend.complete("system", "id u0 | speaker A | at 0.0 s: hi?", seed=7)
        body = stub.requests[0]["body"]
        assert body["model"] == "tiny" and body["seed"] == 7 and body["response_format"] == {"type": "json_object"}
        assert body["messages"][0] == {"role": "system", "content": "system"}
        assert json.loads(response.text) == {"labels": [{"id": "u0", "label": "question"}]}
        assert response.prompt_tokens == 5

    def test_ollama_records_the_digest_not_only_the_tag(self, stub):
        backend = OllamaBackend(LLMSection(model="tiny", base_url=f"{stub.url}/v1"))
        assert backend.model_version() == "tiny@abcdef123456"

    def test_a_local_server_is_asked_its_version_once_and_reached_without_localhost(self, stub):
        backend = OllamaBackend(LLMSection(model="tiny", base_url=f"{stub.url}/v1"))
        for _ in range(3):
            assert backend.complete("s", "u").model == "tiny@abcdef123456"
        assert stub.gets == ["/api/tags"]
        # Windows waits on ::1 before it falls back to 127.0.0.1, on every request
        assert all("localhost" not in cls.default_base_url for cls in (OllamaBackend, VLLMBackend, backends_module.LlamaCppBackend))

    def test_an_answer_stopped_at_max_tokens_is_marked(self, monkeypatch, stub):
        backend = VLLMBackend(LLMSection(provider="vllm", model="tiny", base_url=f"{stub.url}/v1"))
        assert not backend.complete("s", "id u0 | speaker A: hi").cut_off
        stub.cut = "all"
        assert backend.complete("s", "id u0 | speaker A: hi").cut_off
        monkeypatch.setenv("ANTHROPIC_API_KEY", "key")
        assert AnthropicBackend(LLMSection(provider="anthropic", model="claude-x", base_url=f"{stub.url}/v1")).complete("s", "u").cut_off

    def test_a_busy_server_is_retried(self, stub):
        stub.fail_first = 2
        backend = VLLMBackend(LLMSection(provider="vllm", model="tiny", base_url=f"{stub.url}/v1"))
        backend.complete("s", "u")
        assert len(stub.requests) == 3

    def test_a_refusal_waits_as_long_as_the_server_asks(self, stub, monkeypatch):
        slept = []
        monkeypatch.setattr(backends_module.time, "sleep", slept.append)
        stub.fail_first, stub.refused = 2, (429, {"Retry-After": "30"})
        backend = VLLMBackend(LLMSection(provider="vllm", model="tiny", base_url=f"{stub.url}/v1"))
        backend.complete("s", "u")
        assert len(stub.requests) == 3 and slept == [30.0, 30.0]
        stub.fail_first, stub.refused = 1, (503, {})
        backend.complete("s", "u")
        assert slept[-1] == 1.0

    def test_what_a_server_asks_to_wait_is_read_in_every_form_and_kept_within_bounds(self):
        from email.utils import format_datetime
        from datetime import datetime, timedelta, timezone

        retry_after = backends_module.retry_after
        assert retry_after({"retry-after-ms": "1500", "retry-after": "9"}, 2.0) == 1.5
        assert retry_after({"retry-after": "7"}, 2.0) == 7.0
        assert retry_after({"retry-after": "3600"}, 2.0) == 120.0
        assert retry_after({"retry-after": "-3"}, 2.0) == 0.0
        assert 15 <= retry_after({"retry-after": format_datetime(datetime.now(timezone.utc) + timedelta(seconds=20), usegmt=True)}, 2.0) <= 20
        assert retry_after({"retry-after": "soon"}, 2.0) == 2.0 and retry_after({}, 4.0) == 4.0 and retry_after(None, 1.0) == 1.0

    def test_a_server_that_stays_down_is_an_error_not_an_abstention(self, stub):
        stub.fail_first = 10
        backend = VLLMBackend(LLMSection(provider="vllm", model="tiny", base_url=f"{stub.url}/v1"))
        with pytest.raises(LLMBackendError, match="503"):
            backend.complete("s", "u")

    def test_no_server_and_no_model_are_reported_before_the_run(self, stub):
        with pytest.raises(BackendNotAvailableError, match="coding.llm.model"):
            OllamaBackend(LLMSection(base_url=f"{stub.url}/v1")).check_available()
        stub.server.shutdown()
        stub.server.server_close()
        with pytest.raises(BackendNotAvailableError, match="No ollama server"):
            OllamaBackend(LLMSection(model="tiny", base_url=f"{stub.url}/v1")).check_available()

    def test_a_local_server_is_reached_at_its_own_address_and_a_wrong_route_is_told_apart(self, monkeypatch, stub):
        import urllib.error

        backend = OllamaBackend(LLMSection(model="tiny", base_url=stub.url))
        assert backend.base_url == f"{stub.url}/v1"
        backend.check_available()
        assert VLLMBackend(LLMSection(provider="vllm", model="tiny", base_url=f"{stub.url}/")).base_url == f"{stub.url}/v1"
        # an address for a company's API is kept as given
        assert OpenAIBackend(LLMSection(provider="openai", model="m", base_url="https://proxy.example")).base_url == "https://proxy.example"

        def refused(url, *args, **kwargs):
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)

        monkeypatch.setattr(backends_module, "_get", refused)
        with pytest.raises(BackendNotAvailableError, match="A server answers at .*/api, but not as ollama serves its models"):
            OllamaBackend(LLMSection(model="tiny", base_url=f"{stub.url}/api")).check_available()

    def test_cloud_keys_come_from_the_environment_only(self, monkeypatch, stub):
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        with pytest.raises(BackendNotAvailableError, match="OPENAI_API_KEY"):
            OpenAIBackend(LLMSection(provider="openai", model="x")).check_available()
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        backend = OpenAIBackend(LLMSection(provider="openai", model="x", base_url=f"{stub.url}/v1"))
        backend.complete("s", "u")
        assert stub.requests[0]["headers"]["authorization"] == "Bearer sk-test"
        assert backend.model_version() == "tiny"

    def test_openai_is_sent_the_cap_its_reasoning_models_take_and_told_of_their_temperature(self, monkeypatch, stub):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        OpenAIBackend(LLMSection(provider="openai", model="x", base_url=f"{stub.url}/v1")).complete("s", "u")
        assert stub.requests[0]["body"]["max_completion_tokens"] == 8192 and "max_tokens" not in stub.requests[0]["body"]
        VLLMBackend(LLMSection(provider="vllm", model="tiny", base_url=f"{stub.url}/v1")).complete("s", "u")
        assert stub.requests[1]["body"]["max_tokens"] == 8192
        stub.fail_first, stub.refused = 1, (400, {})
        stub.error = {"error": {"message": "Unsupported value: 'temperature' does not support 0.3 with this model."}}
        with pytest.raises(LLMBackendError, match="set coding.llm.temperature to 1"):
            OpenAIBackend(LLMSection(provider="openai", model="x", base_url=f"{stub.url}/v1")).complete("s", "u")

    def test_a_hosted_model_s_answers_are_kept_under_the_name_asked_for_not_the_one_it_answers_with(self, monkeypatch, stub):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        cfg = LLMSection(provider="openai", model="x", base_url=f"{stub.url}/v1")
        backend = OpenAIBackend(cfg)
        before = backends_module.request_key(backend, cfg, "s", "u", 0, 1)
        backend.complete("s", "u")
        assert backend.model_version() == "tiny" and backends_module.request_key(backend, cfg, "s", "u", 0, 1) == before
        local = OllamaBackend(LLMSection(model="tiny", base_url=f"{stub.url}/v1"))
        assert local.key_model() == "tiny@abcdef123456"

    def test_anthropic_messages_api(self, monkeypatch, stub):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "key")
        backend = AnthropicBackend(LLMSection(provider="anthropic", model="claude-x", base_url=f"{stub.url}/v1"))
        backend.check_available()
        response = backend.complete("system text", "id u0 | speaker A | at 0.0 s: hi", seed=3)
        request = stub.requests[0]
        assert request["path"] == "/v1/messages" and request["body"]["system"] == "system text"
        assert "seed" not in request["body"] and request["headers"]["x-api-key"] == "key"
        assert json.loads(response.text)["labels"][0]["label"] == "inform"
        assert response.prompt_tokens == 5 and backend.model_version() == "claude-x"


@pytest.fixture(autouse=True)
def unfinished_in_tmp(monkeypatch, tmp_path):
    """A made-up config has no project folder, so an unfinished coding keeps its answers under tmp_path."""
    real = module.layout_for

    def layout(config, create=True):
        if not hasattr(getattr(config, "project", None), "output_dir"):
            return SimpleNamespace(answers_path=lambda rid, step: tmp_path / "answers" / rid / f"{step}.jsonl")
        return real(config, create=create)

    monkeypatch.setattr(module, "layout_for", layout)


def run_judge(monkeypatch, tmp_path, stub, talk=TALK, **llm):
    path = write_codebook(CODEBOOK, tmp_path / "codebook.yaml")
    monkeypatch.setattr(module, "load_transcript", transcript_of(talk))
    cfg = LLMSection(provider="vllm", model="tiny", base_url=f"{stub.url}/v1", **llm)
    extractor = JudgementExtractor(SimpleNamespace(text=TextSection(), coding=CodingSection(codebook=path, layers=["A", "B"], llm=cfg)))
    return extractor.run(RECORDING, tmp_path)


class TestJudge:
    def test_every_unit_is_coded_with_confidence_and_samples_are_kept(self, monkeypatch, tmp_path, stub):
        result = run_judge(monkeypatch, tmp_path, stub, n_samples=3, batch_size=2)
        assert len(stub.requests) == 3 * 2
        assert [request["body"]["seed"] for request in stub.requests] == [0, 1, 2, 0, 1, 2]
        annotations = result.annotations.sort_values("t_start")
        assert annotations["label"].tolist() == ["question", "inform", "inform"]
        assert annotations["subject_id"].tolist() == ["mother", "child", "mother"]
        assert (annotations["annotator"] == "llm:vllm/tiny").all() and (annotations["tier"] == "acts").all()
        assert (annotations["confidence"] == 1.0).all() and not annotations["needs_review"].any()
        samples = pd.read_parquet(result.artifacts["samples.parquet"])
        assert len(samples) == 9 and set(samples.columns) >= {"unit_id", "sample", "label", "subject_id", "t_start"}
        validate_frame(result.rows, LONG_TABLE_SCHEMA, "long table")
        counts = result.rows.set_index(["subject_id", "feature"])["value"]
        assert counts[("mother", "n_units_judged")] == 2 and counts[("child", "share_needs_review")] == 0

    def test_a_setting_that_only_counts_the_votes_asks_the_model_nothing_again(self, monkeypatch, tmp_path, stub):
        run_judge(monkeypatch, tmp_path, stub, n_samples=3, batch_size=2)
        asked = len(stub.requests)
        result = run_judge(monkeypatch, tmp_path, stub, n_samples=3, batch_size=2, review_threshold=0.9)
        assert len(stub.requests) == asked
        assert any(warning.message.startswith(f"{asked} of {asked} answers were kept") for warning in result.warnings)

    def test_only_the_coded_roles_are_coded_and_the_rest_is_context(self, monkeypatch, tmp_path, stub):
        result = run_judge(monkeypatch, tmp_path, stub, talk=WITH_OTHER, n_samples=1, batch_size=10, coded_roles=["mother"])
        assert len(stub.requests) == 1
        user = stub.requests[0]["body"]["messages"][-1]["content"]
        assert "context | speaker other" in user and "context | speaker B" in user
        assert result.annotations["subject_id"].tolist() == ["mother", "mother"]
        assert set(result.rows["subject_id"]) == {"mother"}

    def test_a_batch_counts_units_not_the_lines_between_them(self, monkeypatch, tmp_path, stub):
        run_judge(monkeypatch, tmp_path, stub, talk=WITH_OTHER, n_samples=1, batch_size=1, context_units=1, coded_roles=["mother"])
        assert len(stub.requests) == 2
        second = stub.requests[1]["body"]["messages"][-1]["content"]
        # the one line of context before the second mother unit is the child's answer
        assert second.index("context only") < second.index("speaker B") < second.index("id u1 |")
        assert "speaker other" not in second

    def test_a_coded_role_that_is_not_a_role_is_refused(self, tmp_path):
        path = write_codebook(CODEBOOK, tmp_path / "codebook.yaml")
        config = SimpleNamespace(
            text=TextSection(),
            project=SimpleNamespace(roles=["mother", "child"]),
            coding=CodingSection(codebook=path, llm=LLMSection(model="tiny", coded_roles=["kid"])),
        )
        with pytest.raises(ConfigError, match="kid"):
            JudgementExtractor(config).check_available()

    def test_disagreeing_samples_send_the_unit_to_review(self, monkeypatch, tmp_path, stub):
        answers = iter(["question", "inform", "question"] * 10)
        stub.label = lambda text: next(answers) if text == "ok" else "inform"
        result = run_judge(monkeypatch, tmp_path, stub, n_samples=3, batch_size=10)
        flagged = result.annotations[result.annotations["needs_review"]]
        assert flagged["t_start"].tolist() == [4.0]
        assert any(warning.check == "llm_review" for warning in result.warnings)

    def test_an_answer_cut_off_before_any_code_stops_the_step_and_says_what_to_raise(self, monkeypatch, tmp_path, stub):
        stub.cut = "all"
        with pytest.raises(LLMBackendError, match="raise coding.llm.max_tokens"):
            run_judge(monkeypatch, tmp_path, stub, n_samples=1)

    def test_an_answer_cut_off_partway_keeps_what_came_and_warns(self, monkeypatch, tmp_path, stub):
        stub.cut = "part"
        result = run_judge(monkeypatch, tmp_path, stub, n_samples=1, batch_size=10)
        coded = result.annotations.sort_values("t_start")
        # the units the answer did not reach are not ones the model could not tell
        assert coded["abstained"].tolist() == [False, False, False] and coded["needs_review"].tolist() == [False, True, True]
        warning = next(warning for warning in result.warnings if warning.check == "llm_cut_off")
        assert warning.message.startswith("1 of 1 answers were cut off")
        samples = pd.read_parquet(result.artifacts["samples.parquet"]).sort_values("t_start")
        assert samples["problem"].tolist() == ["", "cut off before this unit", "cut off before this unit"]
        answers = pd.read_parquet(result.artifacts["answers.parquet"])
        assert answers["cut_off"].tolist() == [True] and answers["unit_ids"].iloc[0].split() == sorted(samples["unit_id"])

    def test_a_model_that_never_answers_in_format_leaves_every_unit_to_a_person_and_warns(self, monkeypatch, tmp_path, stub):
        stub.label = lambda text: "something else"
        result = run_judge(monkeypatch, tmp_path, stub, n_samples=1)
        assert not result.annotations["abstained"].any() and result.annotations["needs_review"].all()
        assert result.annotations["label"].isna().all()
        warning = next(warning for warning in result.warnings if warning.check == "llm_unusable_answers")
        assert "a label not in the codebook 3" in warning.message and "something else" in warning.message
        assert "llm_single_sample" in {warning.check for warning in result.warnings}

    def test_codebooks_it_cannot_code_are_refused(self, tmp_path):
        config = SimpleNamespace(text=TextSection(), coding=CodingSection(codebook=None))
        with pytest.raises(BackendNotAvailableError, match="coding.codebook"):
            JudgementExtractor(config)._codebook()
        several = Codebook(name="x", unit="utterance", mutually_exclusive=False, codes=CODEBOOK.codes)
        config = SimpleNamespace(text=TextSection(), coding=CodingSection(codebook=write_codebook(several, tmp_path / "c.yaml")))
        with pytest.raises(CodebookError, match="mutually exclusive"):
            JudgementExtractor(config)._codebook()

    def test_judge_only_runs_by_default_when_layer_b_is_asked_for(self, tmp_path):
        raw = tmp_path / "raw" / "r1"
        raw.mkdir(parents=True)
        config = tmp_path / "project.yaml"
        scaffold_project_config(config, name="demo", raw_dir=tmp_path / "raw", output_dir=tmp_path / "out", roles=("parent", "child"))
        assert "coding.judge" not in build_dag(resolve_config(config)).nodes
        data = yaml.safe_load(config.read_text(encoding="utf-8"))
        data.setdefault("coding", {})["layers"] = ["A", "B"]
        config.write_text(yaml.safe_dump(data), encoding="utf-8")
        assert "coding.judge" in build_dag(resolve_config(config)).nodes


class TestShow:
    def test_words_only_leave_the_timing_out(self, monkeypatch):
        monkeypatch.setattr(module, "load_transcript", transcript_of(TALK))
        found = coding_units(PER_TRACK, RECORDING, "utterance")
        _, user = build_annotation_prompt(CODEBOOK, found, None, show=[])
        assert "id u0 | speaker A: where is it?" in user
        assert " s," not in user and "pause" not in user

    def test_voice_is_measured_against_the_speaker_s_own_lines(self, monkeypatch, tmp_path):
        monkeypatch.setattr(module, "load_transcript", transcript_of(TALK))
        found = coding_units(PER_TRACK, RECORDING, "utterance")
        frames = pd.DataFrame({
            "subject_id": ["mother"] * 4 + ["child"] * 2,
            "t_start": [0.5, 1.0, 4.2, 4.6, 2.0, 2.5],
            "feature": "f0_semitone",
            "value": [2.0, 2.0, 4.0, 4.0, 9.0, float("nan")],
        })
        rows_file = tmp_path / "prosody.frame.parquet"
        rows_file.write_bytes(b"")
        monkeypatch.setattr(module, "prosody_rows_file", lambda config, rid: rows_file)
        monkeypatch.setattr(module, "read_long_table", lambda path, **kw: frames[frames["feature"].isin(kw["features"])])
        out = module.voice_figures(None, "r1", found, ["timing", "pitch", "rate"]).set_index("unit_id")
        assert out["pitch"].tolist() == [-1.0, 0.0, 1.0]
        # where is it? is 3 words in 2 s and ok 1 word in 1 s: 1.5 and 1.0 words/s against a median of 1.25
        assert out.loc["u0", "rate"] == pytest.approx(20.0) and out.loc["u2", "rate"] == pytest.approx(-20.0)

    def test_the_prompt_says_what_the_voice_figures_are_and_leaves_out_a_missing_one(self, monkeypatch):
        monkeypatch.setattr(module, "load_transcript", transcript_of(TALK))
        found = coding_units(PER_TRACK, RECORDING, "utterance").assign(pitch=[-1.0, float("nan"), 1.0], rate=[20.0, 0.0, -20.0])
        system, user = build_annotation_prompt(CODEBOOK, found, None, show=["timing", "pitch", "rate"])
        assert "pitch in semitones, speech rate in percent, against the median of that speaker's lines" in system
        assert "after a 1.0 s pause | pitch +1.0 st, rate -20%: ok" in user
        assert "| rate +0%: it is red" in user

    @pytest.mark.parametrize("show,needed", [(["timing", "loudness"], True), (["pitch"], True), (["timing", "rate"], False)])
    def test_pitch_or_loudness_put_the_voice_step_before_it(self, show, needed):
        config = SimpleNamespace(text=TextSection(), coding=CodingSection(layers=["A", "B"], llm=LLMSection(show=show)))
        assert ("prosody.frame" in JudgementExtractor.dependencies(config)) == needed


def label_by_text_and_seed(user, seed):
    found = re.findall(r"^id (u\d+) \|.*?: (.*)$", user, re.MULTILINE)
    return json.dumps({"labels": [{"id": unit_id, "label": ("question", "inform")[zlib.crc32(f"{text}|{seed}".encode()) % 2]} for unit_id, text in found]})


class TestAtOnce:
    def cfg(self, concurrency):
        return LLMSection(model="tiny", n_samples=3, batch_size=1, seed=5, concurrency=concurrency)

    def test_the_codes_are_the_same_table_in_the_same_order_whichever_comes_back_first(self, monkeypatch):
        monkeypatch.setattr(module, "load_transcript", transcript_of(TALK))
        lines = coding_units(PER_TRACK, RECORDING, "utterance")
        one = CountingBackend(label_by_text_and_seed)
        three = CountingBackend(label_by_text_and_seed, gate=3, delay=lambda user, seed: 0.03 if "id u0 |" in user else 0.0)
        alone = sample_labels(lines, CODEBOOK, one, self.cfg(1))
        together = sample_labels(lines, CODEBOOK, three, self.cfg(4))
        pd.testing.assert_frame_equal(alone, together)
        assert alone["unit_id"].tolist() == ["u0", "u1", "u2"] * 3 and alone["sample"].tolist() == [0] * 3 + [1] * 3 + [2] * 3
        assert {key: alone.attrs[key] for key in ("cut_off", "requests", "kept")} == {"cut_off": 0, "requests": 9, "kept": 0}
        assert alone.attrs == together.attrs and len(alone.attrs["answers"]) == 9
        # the samples of one batch are asked one after another, the batches side by side
        assert [seed for _, seed in one.calls] == [5, 6, 7] * 3
        for unit_id in ("u0", "u1", "u2"):
            assert [seed for user, seed in three.calls if f"id {unit_id} |" in user] == [5, 6, 7]
        assert one.most == 1 and three.most == 3 and sorted(three.calls) == sorted(one.calls) and three.finished != one.finished

    def test_an_answer_cut_off_before_any_code_keeps_the_rest_from_going_out(self, monkeypatch):
        monkeypatch.setattr(module, "load_transcript", transcript_of(TALK))
        backend = CountingBackend(lambda user, seed: "", gate=4, cut_off=True)
        with pytest.raises(LLMBackendError, match="raise coding.llm.max_tokens"):
            sample_labels(coding_units(PER_TRACK, RECORDING, "utterance"), CODEBOOK, backend, self.cfg(4))
        assert len(backend.calls) == 1

    def test_a_try_after_a_failure_asks_only_for_the_answers_still_missing(self, monkeypatch, tmp_path):
        monkeypatch.setattr(module, "load_transcript", transcript_of(TALK))
        lines, kept = coding_units(PER_TRACK, RECORDING, "utterance"), tmp_path / "unfinished" / "answers.jsonl"
        failing = CountingBackend(label_by_text_and_seed, fail_at=5)
        with pytest.raises(RuntimeError, match="fell over"):
            sample_labels(lines, CODEBOOK, failing, self.cfg(1), kept_at=kept)
        assert len(kept.read_text(encoding="utf-8").splitlines()) == 4
        again = CountingBackend(label_by_text_and_seed)
        resumed = sample_labels(lines, CODEBOOK, again, self.cfg(1), kept_at=kept)
        assert len(again.calls) == 5 and resumed.attrs["kept"] == 4
        whole = sample_labels(lines, CODEBOOK, CountingBackend(label_by_text_and_seed), self.cfg(1))
        pd.testing.assert_frame_equal(resumed, whole)

    def test_an_answer_is_kept_only_for_the_same_frames(self, monkeypatch, tmp_path):
        monkeypatch.setattr(module, "load_transcript", transcript_of(TALK))
        lines, kept = coding_units(PER_TRACK, RECORDING, "utterance"), tmp_path / "answers.jsonl"
        frames = {unit_id: [unit_id.encode()] for unit_id in ("u0", "u1", "u2")}
        sample_labels(lines, CODEBOOK, CountingBackend(label_by_text_and_seed), self.cfg(1), frames=frames, kept_at=kept)
        same = CountingBackend(label_by_text_and_seed)
        sample_labels(lines, CODEBOOK, same, self.cfg(1), frames=frames, kept_at=kept)
        other = CountingBackend(label_by_text_and_seed)
        sample_labels(lines, CODEBOOK, other, self.cfg(1), frames={**frames, "u1": [b"another frame"]}, kept_at=kept)
        assert same.calls == [] and len(other.calls) == 3

    def test_requests_sent_at_once_are_kept_with_the_results_and_said_in_the_report(self, monkeypatch, tmp_path, stub):
        result = run_judge(monkeypatch, tmp_path, stub, n_samples=3, batch_size=1, concurrency=4)
        assert len(stub.requests) == 9 and len(pd.read_parquet(result.artifacts["samples.parquet"])) == 9
        assert result.annotations.sort_values("t_start")["label"].tolist() == ["question", "inform", "inform"]
        assert all(spec.params["concurrency"] == 4 for spec in result.specs)
        assert any(warning.check == "llm_at_once" and "same seed" in warning.message for warning in result.warnings)
        single = run_judge(monkeypatch, tmp_path, stub, n_samples=3, batch_size=1)
        assert all("concurrency" not in spec.params for spec in single.specs)
        assert not any(warning.check == "llm_at_once" for warning in single.warnings)

    def test_concurrency_changes_how_a_version_runs_and_not_its_key(self, tmp_path, capsys):
        from macaw.cli.run import _echo_reporting

        write_codebook(CODEBOOK, tmp_path / "acts.yaml")
        coding = {"layers": ["A", "B"], "codebook": "acts.yaml", "llm": {"model": "tiny"}, "judges": {"words": {"show": []}}}
        steps = ("coding.judge", "coding.judge.words")
        path = project_with(tmp_path, coding)
        before = {name: hash_extractor_config(resolve_config(path), name) for name in steps}
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        data["coding"]["llm"]["concurrency"] = 2
        data["coding"]["judges"]["words"]["concurrency"] = 6
        path.write_text(yaml.safe_dump(data), encoding="utf-8")
        resolved = resolve_config(path)
        assert {name: hash_extractor_config(resolved, name) for name in steps} == before
        assert resolved.coding.judge_settings("words")[1].concurrency == 6 and resolved.coding.llm.concurrency == 2
        with pytest.raises(ValueError, match="greater than or equal to 1"):
            CodingSection(judges={"words": {"concurrency": 0}})
        _echo_reporting(resolved, build_dag(resolved), [])
        shown = capsys.readouterr().out
        assert "coding.judge keeps 2 requests under way per recording, up to 8 in all" in shown
        assert "coding.judge.words keeps 6 requests under way per recording, up to 24 in all" in shown


def project_with(tmp_path, coding):
    (tmp_path / "raw" / "r1").mkdir(parents=True, exist_ok=True)
    config = tmp_path / "project.yaml"
    scaffold_project_config(config, name="demo", raw_dir=tmp_path / "raw", output_dir=tmp_path / "out", roles=("parent", "child"))
    data = yaml.safe_load(config.read_text(encoding="utf-8"))
    data["coding"] = coding
    config.write_text(yaml.safe_dump(data), encoding="utf-8")
    return config


class TestVersions:
    def test_a_version_takes_coding_llm_and_changes_what_it_names(self, tmp_path):
        coding = CodingSection(
            codebook=tmp_path / "k1.yaml", llm=LLMSection(model="qwen3:8b"),
            judges={"k0": {"codebook": tmp_path / "k0.yaml"}, "words": {"show": [], "n_samples": 1}},
        )
        assert coding.judge_settings("k0") == (tmp_path / "k0.yaml", coding.llm)
        codebook, llm = coding.judge_settings("words")
        assert codebook == tmp_path / "k1.yaml" and llm.model == "qwen3:8b" and llm.show == [] and llm.n_samples == 1
        assert coding.llm.show == ["timing"]

    def test_a_name_that_cannot_be_a_step_is_refused(self):
        with pytest.raises(ValueError, match="letters, digits and _"):
            CodingSection(judges={"k 0": {}})

    def test_each_version_is_its_own_step_keyed_on_its_own_settings(self, tmp_path):
        write_codebook(CODEBOOK, tmp_path / "acts.yaml")
        write_codebook(CODEBOOK, tmp_path / "k0.yaml")
        config = project_with(tmp_path, {
            "layers": ["A", "B"], "codebook": "acts.yaml", "llm": {"model": "tiny"},
            "judges": {"k0": {"codebook": "k0.yaml"}, "words": {"show": []}},
        })
        resolved = resolve_config(config)
        assert {"coding.judge", "coding.judge.k0", "coding.judge.words"} <= set(build_dag(resolved).nodes)
        before = {name: hash_extractor_config(resolved, name) for name in ("coding.judge", "coding.judge.k0", "coding.judge.words")}
        write_codebook(Codebook(name="acts", unit="utterance", codes=CODEBOOK.codes[:1] + [CodeDefinition("other", "x")]), tmp_path / "k0.yaml")
        after = {name: hash_extractor_config(resolve_config(config), name) for name in before}
        assert [before[name] == after[name] for name in before] == [True, False, True]

    def test_a_version_codes_under_its_own_name_and_layer_and_waits_for_nobody(self, monkeypatch, tmp_path, stub):
        path = write_codebook(CODEBOOK, tmp_path / "codebook.yaml")
        monkeypatch.setattr(module, "load_transcript", transcript_of(TALK))
        answers = iter(["question", "inform", "question"] * 10)
        stub.label = lambda text: next(answers) if text == "ok" else "inform"
        coding = CodingSection(
            codebook=path, layers=["A", "B"], llm=LLMSection(provider="vllm", model="tiny", base_url=f"{stub.url}/v1", n_samples=3),
            judges={"words": {"show": []}},
        )
        config = SimpleNamespace(text=TextSection(), coding=coding, project=SimpleNamespace(roles=["mother", "child"]))
        module.register_judge_versions(config)
        version = module._VERSIONS["words"]
        result = version(config).run(RECORDING, tmp_path)
        assert set(result.annotations["annotator"]) == {"words"} and set(result.annotations["layer"]) == {"B.words"}
        assert set(result.rows["feature"]) == {"n_units_judged_words", "share_abstained_words", "share_needs_review_words"}
        assert "after a" not in stub.requests[0]["body"]["messages"][-1]["content"]
        assert not any(warning.check == "llm_review" for warning in result.warnings)
        assert version.name == "coding.judge.words" and version.wanted_by_default(config)

    def test_a_note_by_task_follows_the_project_s_and_a_version_can_leave_it_out(self, monkeypatch, tmp_path, stub):
        from macaw.qc.boilerplate import _judge_version

        path = write_codebook(CODEBOOK, tmp_path / "codebook.yaml")
        monkeypatch.setattr(module, "load_transcript", transcript_of(TALK))
        llm = LLMSection(
            provider="vllm", model="tiny", base_url=f"{stub.url}/v1", n_samples=1, notes="A is the mother.",
            notes_by={"task": {"alpha": "They sort cards.", "beta": ""}},
        )
        coding = CodingSection(codebook=path, layers=["A", "B"], llm=llm, judges={"plain": {"notes_by": {}}})
        config = SimpleNamespace(text=TextSection(), coding=coding, project=SimpleNamespace(roles=["mother", "child"]))
        module.register_judge_versions(config)
        recording = SimpleNamespace(**{**vars(RECORDING), "entities": lambda: {"group_id": "1", "session_id": None, "task": "alpha", "run": None}})
        result = JudgementExtractor(config).run(recording, tmp_path)
        assert "Notes from the researchers: A is the mother.\nThey sort cards.\n" in text_of(stub.requests[0]["body"]["messages"][0]["content"])
        assert result.specs[0].params["notes"] == "A is the mother." and result.specs[0].params["notes_by"] == {"task": {"alpha": "They sort cards."}}
        plain = module._VERSIONS["plain"](config).run(recording, tmp_path)
        assert "They sort cards." not in text_of(stub.requests[-1]["body"]["messages"][0]["content"])
        said = _judge_version(config, plain.specs[0].params, plain.specs[0])
        assert said.endswith("Its prompt left out the note for the recording's task.")
        assert "notes_by" not in plain.specs[0].params

    def test_the_run_plan_warns_about_a_version_that_sends_the_transcript_to_a_cloud_service(self, tmp_path, capsys):
        from macaw.cli.run import _echo_reporting

        write_codebook(CODEBOOK, tmp_path / "acts.yaml")
        config = project_with(tmp_path, {
            "layers": ["A", "B"], "codebook": "acts.yaml", "llm": {"model": "tiny"},
            "judges": {"cloud": {"provider": "openai", "model": "gpt-x", "n_samples": 1}},
        })
        resolved = resolve_config(config)
        _echo_reporting(resolved, build_dag(resolved), [])
        shown = capsys.readouterr().out
        assert "coding.judge sends 5 x" in shown and "coding.judge.cloud sends 1 x" in shown
        assert "sent to" in shown and "OpenAI" in shown

    def test_versions_stay_out_of_the_review_queue(self, tmp_path):
        config = project_with(tmp_path, {"layers": ["A", "B"]})
        resolved = resolve_config(config)
        rows = pd.DataFrame({
            "recording_id": "r1", "subject_id": "a", "tier": "acts", "t_start": [0.0, 0.0], "t_end": [1.0, 1.0],
            "label": ["inform", "inform"], "annotator": ["llm:vllm/tiny", "words"], "layer": ["B", "B.words"],
            "confidence": [0.4, 0.4], "abstained": False, "needs_review": True, "group_id": "1", "session_id": None,
            "task": None, "run": None, "execution_id": "e1", "config_hash": "h1",
        })
        for step, written in zip(("coding.judge", "coding.judge.words"), (rows.iloc[[0]], rows.iloc[[1]])):
            write_annotations(coerce_frame(written, ANNOTATION_SCHEMA, "annotations"), layout_for(resolved).step_annotations_path("r1", step))
        assert export_review(resolved, ["r1"])["annotator"].tolist() == ["llm:vllm/tiny"]


class TestReview:
    @pytest.fixture
    def project(self, tmp_path):
        (tmp_path / "raw" / "r1").mkdir(parents=True)
        config = tmp_path / "project.yaml"
        scaffold_project_config(config, name="demo", raw_dir=tmp_path / "raw", output_dir=tmp_path / "out", roles=("parent", "child"))
        resolved = resolve_config(config)
        rows = pd.DataFrame({
            "recording_id": "r1", "subject_id": ["a", "b", "a"], "tier": "acts", "t_start": [0.0, 2.0, 4.0],
            "t_end": [1.0, 3.0, 5.0], "label": ["inform", "question", None], "annotator": "llm:vllm/tiny",
            "layer": "B", "confidence": [1.0, 0.6, 0.4], "abstained": [False, False, True],
            "needs_review": [False, True, True], "group_id": "1", "session_id": None, "task": None, "run": None,
            "execution_id": "e1", "config_hash": "h1",
        })
        write_annotations(coerce_frame(rows, ANNOTATION_SCHEMA, "annotations"), layout_for(resolved).step_annotations_path("r1", "coding.judge"))
        return SimpleNamespace(config=config, resolved=resolved)

    def test_export_fill_in_apply_and_export_again(self, project, tmp_path):
        result = CliRunner().invoke(app, ["review", "-c", str(project.config), "--export", str(tmp_path / "q.csv")])
        assert result.exit_code == 0, result.output
        queue = read_queue(tmp_path / "q.csv")
        # the one unit the model was sure of comes as a random check
        assert queue["t_start"].tolist() == [0.0, 2.0, 4.0]
        assert queue["reason"].tolist() == ["random_check", "low_confidence", "abstained"]

        queue.loc[queue["t_start"] == 2.0, ["decision", "reviewer"]] = ["inform", "ann"]
        queue.to_csv(tmp_path / "q.csv", index=False)
        result = CliRunner().invoke(app, ["review", "-c", str(project.config), "--apply", str(tmp_path / "q.csv")])
        assert result.exit_code == 0, result.output
        assert "r1: 1" in result.output and "random check" not in result.output

        reviewed = pd.read_parquet(layout_for(project.resolved).reviewed_codes_path("r1"))
        assert reviewed[["annotator", "label", "t_start"]].values.tolist() == [["ann", "inform", 2.0]]
        assert export_review(project.resolved, ["r1"])["t_start"].tolist() == [0.0, 4.0]

        # the same decision applied twice is still one row
        apply_review(project.resolved, queue)
        assert len(pd.read_parquet(layout_for(project.resolved).reviewed_codes_path("r1"))) == 1

    def test_a_recording_queues_by_its_own_review_threshold(self, project):
        queued = export_review(project.resolved, ["r1"])
        assert queued.loc[queued["t_start"] == 2.0, "reason"].tolist() == ["low_confidence"]
        from pathlib import Path

        own = Path(project.resolved.project.recording_config_dir) / "r1.yaml"
        own.parent.mkdir(parents=True, exist_ok=True)
        own.write_text("coding:\n  llm:\n    review_threshold: 0.5\n", encoding="utf-8")
        queued = export_review(resolve_config(project.config), ["r1"])
        assert queued.loc[queued["t_start"] == 2.0, "reason"].tolist() != ["low_confidence"]

    def test_the_exported_queue_shows_the_models_votes_and_reasons(self, project, tmp_path):
        from macaw.coding.llm.judge import SAMPLES_NAME, JudgementExtractor

        folder = layout_for(project.resolved).artifacts_dir("r1", JudgementExtractor.name)
        folder.mkdir(parents=True)
        pd.DataFrame({
            "unit_id": [1, 1, 1], "sample": [0, 1, 2], "label": ["question", "inform", None], "subject_id": "b",
            "t_start": 2.0, "t_end": 3.0, "reason": ["rising pitch", "states a fact", "cannot tell"],
        }).to_parquet(folder / SAMPLES_NAME, index=False)
        result = CliRunner().invoke(app, ["review", "-c", str(project.config), "--export", str(tmp_path / "q.csv")])
        assert result.exit_code == 0, result.output
        queue = read_queue(tmp_path / "q.csv").set_index("t_start")
        assert queue.at[2.0, "votes"] == "question: 1, inform: 1"
        assert queue.at[2.0, "model_reasons"] == "question: rising pitch | inform: states a fact | -: cannot tell"
        assert pd.isna(queue.at[4.0, "votes"])

    def test_a_random_check_says_how_often_sure_answers_are_wrong(self, project, tmp_path):
        queue = export_review(project.resolved, ["r1"])
        queue.loc[queue["reason"] == "random_check", ["decision", "reviewer"]] = ["question", "ann"]
        queue.to_csv(tmp_path / "q.csv", index=False)
        result = CliRunner().invoke(app, ["review", "-c", str(project.config), "--apply", str(tmp_path / "q.csv")])
        assert "random check: a person coded 1 of 1 units the model was sure of otherwise" in result.output
        from macaw.qc.report import _model_coding

        row = _model_coding(project.resolved, layout_for(project.resolved), "r1")
        assert "a person coded 1 of 1 units the model was sure of, drawn at random, otherwise" in row["decided"]


class TestRandomCheck:
    def units(self, recordings=("r1", "r2"), n=12):
        rows = [
            {"recording_id": rid, "subject_id": "a", "tier": "acts", "t_start": float(i), "t_end": i + 0.5, "label": "inform",
             "annotator": "llm", "layer": "B", "confidence": 0.4 if i == 0 else 1.0, "abstained": False, "needs_review": i == 0,
             "group_id": rid, "session_id": None, "task": None, "run": None, "execution_id": "e1", "config_hash": "h1"}
            for rid in recordings for i in range(n)
        ]
        return coerce_frame(pd.DataFrame(rows), ANNOTATION_SCHEMA, "annotations")

    def test_drawn_per_recording_among_the_sure_units_the_same_way_each_time(self):
        from macaw.coding.review_queue import build_queue, random_checks

        units = self.units()
        queue = build_queue(units, threshold=0.7)
        drawn = random_checks(units, queue, per_recording=3, seed=0)
        assert drawn.groupby("recording_id").size().to_dict() == {"r1": 3, "r2": 3}
        assert (drawn["reason"] == "random_check").all() and 0.0 not in set(drawn["t_start"])
        assert drawn.equals(random_checks(units, queue, per_recording=3, seed=0))
        assert not drawn.equals(random_checks(units, queue, per_recording=3, seed=1))
        assert random_checks(units, queue, per_recording=0, seed=0).empty
        assert len(random_checks(units, queue, per_recording=50, seed=0)) == 22

    def test_how_many_to_check_never_codes_anything_again(self, tmp_path):
        hashes = []
        for name, drawn in (("five", 5), ("twenty", 20)):
            write_codebook(CODEBOOK, tmp_path / name / "acts.yaml")
            config = project_with(tmp_path / name, {"layers": ["A", "B"], "codebook": "acts.yaml", "llm": {"model": "tiny", "review_random": drawn}})
            hashes.append(hash_extractor_config(resolve_config(config), "coding.judge"))
        assert hashes[0] == hashes[1]


class TestWhatTheModelIsTold:
    def test_a_codebook_of_names_alone_is_coded_and_a_half_written_one_is_not(self, monkeypatch, tmp_path):
        names = Codebook(name="acts", unit="utterance", codes=[CodeDefinition("question", ""), CodeDefinition("inform", "")])
        config = SimpleNamespace(text=TextSection(), coding=CodingSection(codebook=write_codebook(names, tmp_path / "k0.yaml")))
        assert JudgementExtractor(config)._codebook().names_only()
        monkeypatch.setattr(module, "load_transcript", transcript_of(TALK))
        system, _ = build_annotation_prompt(names, coding_units(PER_TRACK, RECORDING, "utterance"))
        assert "## question\n\n## inform\n" in system
        half = Codebook(name="acts", unit="utterance", codes=[CODEBOOK.codes[0], CodeDefinition("inform", "")])
        config = SimpleNamespace(text=TextSection(), coding=CodingSection(codebook=write_codebook(half, tmp_path / "half.yaml")))
        with pytest.raises(CodebookError, match="'inform' has no description"):
            JudgementExtractor(config)._codebook()

    def test_the_researchers_note_goes_in_as_written(self, monkeypatch):
        monkeypatch.setattr(module, "load_transcript", transcript_of(TALK))
        system, _ = build_annotation_prompt(CODEBOOK, coding_units(PER_TRACK, RECORDING, "utterance"), notes=" A is the mother, on the left. ")
        assert "Notes from the researchers: A is the mother, on the left.\n" in system

    def test_reasons_are_asked_for_and_kept_with_each_answer(self, monkeypatch, tmp_path, stub):
        stub.reason = lambda text: "ends in a question mark" if "?" in text else "states a fact"
        result = run_judge(monkeypatch, tmp_path, stub, n_samples=1, reasons=True)
        assert '"reason": "<what it rests on>"' in stub.requests[0]["body"]["messages"][0]["content"]
        samples = pd.read_parquet(result.artifacts["samples.parquet"]).sort_values("t_start")
        assert samples["reason"].tolist() == ["ends in a question mark", "states a fact", "states a fact"]
        assert parse_annotation_response('{"labels": [{"id": "u0", "label": "inform"}]}', CODEBOOK, ["u0"])["reason"].tolist() == [""]


class TestThinking:
    def test_each_local_server_is_told_in_its_own_terms_and_null_sends_nothing(self, stub):
        OllamaBackend(LLMSection(model="tiny", base_url=f"{stub.url}/v1", think=False)).complete("s", "u")
        VLLMBackend(LLMSection(provider="vllm", model="tiny", base_url=f"{stub.url}/v1", think=True)).complete("s", "u")
        OllamaBackend(LLMSection(model="tiny", base_url=f"{stub.url}/v1")).complete("s", "u")
        first, second, third = (request["body"] for request in stub.requests)
        assert first["reasoning_effort"] == "none"
        assert second["chat_template_kwargs"] == {"enable_thinking": True}
        assert "reasoning_effort" not in third and "chat_template_kwargs" not in third

    def test_a_cloud_service_is_refused_rather_than_left_as_it_is(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        with pytest.raises(BackendNotAvailableError, match="think"):
            OpenAIBackend(LLMSection(provider="openai", model="x", think=False)).check_available()


class TestFrames:
    def test_pictures_follow_the_words_in_each_protocol(self, monkeypatch, stub):
        VLLMBackend(LLMSection(provider="vllm", model="tiny", base_url=f"{stub.url}/v1")).complete("s", "u", images=[b"one", b"two"])
        content = stub.requests[0]["body"]["messages"][-1]["content"]
        assert content[0] == {"type": "text", "text": "u"} and len(content) == 3
        assert content[1] == {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,b25l"}}
        monkeypatch.setenv("ANTHROPIC_API_KEY", "key")
        AnthropicBackend(LLMSection(provider="anthropic", model="claude-x", base_url=f"{stub.url}/v1")).complete("s", "u", images=[b"one"])
        blocks = stub.requests[1]["body"]["messages"][0]["content"]
        assert blocks == [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "b25l"}}, {"type": "text", "text": "u"}]

    def test_each_unit_goes_alone_with_its_frames(self, monkeypatch, tmp_path, stub):
        # the last unit falls after the video stopped
        monkeypatch.setattr(module, "unit_frames", lambda config, recording, units, directory: {"u0": [b"a", b"b", b"c"], "u1": [b"a"], "u2": []})
        result = run_judge(monkeypatch, tmp_path, stub, n_samples=1, batch_size=20, show=["timing", "frames"])
        assert len(stub.requests) == 3
        contents = [request["body"]["messages"][-1]["content"] for request in stub.requests]
        assert [len(content) - 1 if isinstance(content, list) else 0 for content in contents] == [3, 1, 0]
        assert "comes with up to 3 frames from the video" in stub.requests[0]["body"]["messages"][0]["content"]
        assert result.annotations.sort_values("t_start")["label"].tolist() == ["question", "inform", "inform"]
        assert any(warning.check == "llm_no_frames" and warning.message.startswith("1 of 3 units") for warning in result.warnings)

    def test_frames_come_from_the_speaker_s_own_camera_else_the_main_video(self, monkeypatch, tmp_path):
        from macaw.project.recording import MediaFile, Recording, Subject

        taken = []

        def extract(src, at_s, dest, *, long_side=None, square_pixels=False):
            taken.append((src.name, round(at_s, 3), long_side))
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"jpg")
            return dest

        monkeypatch.setattr(module, "extract_frame", extract)
        monkeypatch.setattr(module, "apply_prep_timing", lambda config, recording: None)
        # the child's camera stops at 5.8 s of its own clock, 7.8 s of the recording's
        monkeypatch.setattr(module, "video_length", lambda path: {"room.mp4": 100.0, "child.mp4": 5.8}[path.name])
        media = [
            video_file(tmp_path / "room.mp4", ["mother"], uses=("body",), duration_s=100.0, offset_s=1.0),
            video_file(tmp_path / "child.mp4", ["child"], duration_s=50.0, offset_s=-2.0),
            MediaFile(tmp_path / "a.wav", "audio", duration_s=200.0),
        ]
        recording = Recording("r1", tmp_path, subjects=[Subject("mother"), Subject("child")], media=media)
        units = pd.DataFrame({
            "unit_id": ["u0", "u1", "u2"], "subject_id": ["mother", "child", "child"],
            "t_start": [0.0, 3.0, 9.0], "t_end": [6.0, 4.2, 10.0],
        })
        frames = module.unit_frames(None, recording, units, tmp_path / "frames")
        assert frames == {"u0": [b"jpg"] * 3, "u1": [b"jpg"] * 2, "u2": []}
        assert taken == [
            ("room.mp4", 0.0, 960), ("room.mp4", 2.0, 960), ("room.mp4", 4.0, 960),
            ("child.mp4", 5.2, 960), ("child.mp4", 5.6, 960),
        ]
        with pytest.raises(UnreadableMediaError, match="no video"):
            module.unit_frames(None, Recording("r1", tmp_path, media=media[2:]), units, tmp_path / "frames")

    def test_frames_need_the_prepared_video_and_a_cloud_service_is_told_they_go_too(self):
        cfg = LLMSection(provider="openai", model="x", show=["frames"])
        config = SimpleNamespace(text=TextSection(), coding=CodingSection(layers=["A", "B"], llm=cfg))
        assert {"prep.media", "prep.video"} <= set(JudgementExtractor.dependencies(config))
        assert module.cloud_notice(OpenAIBackend(cfg), cfg).endswith("Frames of the video are sent there too.")
        assert module.cloud_notice(OllamaBackend(cfg), cfg) is None


class TestExamples:
    CODED = pd.DataFrame({
        "recording_id": "r1",
        "subject_id": ["mother", "child", "mother", "child", "mother"],
        "t_start": [0.0, 1.4, 4.0, 10.0, 0.0],
        "t_end": [2.0, 3.1, 5.0, 11.0, 2.0],
        "label": ["question", "inform", "inform", "inform", "greeting"],
    })

    def test_drawn_by_code_with_the_words_and_the_line_before(self, monkeypatch):
        from macaw.coding.examples import draw_examples

        monkeypatch.setattr(module, "load_transcript", transcript_of(TALK))
        lines = {"r1": coding_units(PER_TRACK, RECORDING, "utterance")}
        table, report = draw_examples(self.CODED, lines, CODEBOOK, per_code=5)
        assert report.counts == {"question": (1, 1), "inform": (2, 2)}
        assert report.no_words == 1 and report.not_in_codebook == {"greeting": 1}
        assert table[["code", "speaker", "text", "before"]].values.tolist() == [
            ["question", "A", "where is it?", ""], ["inform", "B", "it is red", "A: where is it?"], ["inform", "A", "ok", "B: it is red"],
        ]
        one, _ = draw_examples(self.CODED, lines, CODEBOOK, per_code=1, seed=3)
        again, _ = draw_examples(self.CODED, lines, CODEBOOK, per_code=1, seed=3)
        assert len(one) == 2 and one.equals(again)

    def test_a_table_people_edited_is_read_and_checked_against_the_codebook(self, tmp_path):
        from macaw.coding.examples import read_examples

        path = tmp_path / "examples.csv"
        pd.DataFrame({"code": ["inform", "question"], "text": ["it is red", " "], "why": ["a fact", ""]}).to_csv(path, index=False)
        table = read_examples(path, CODEBOOK)
        assert table[["code", "text", "why", "before"]].values.tolist() == [["inform", "it is red", "a fact", ""]]
        pd.DataFrame({"code": ["greeting"], "text": ["hi"]}).to_csv(path, index=False)
        with pytest.raises(CodebookError, match="greeting not in codebook 'acts'"):
            read_examples(path, CODEBOOK)

    def test_a_table_saved_in_a_spreadsheet_s_local_encoding_is_refused_with_how_to_save_it(self, tmp_path):
        from macaw.coding.examples import read_examples

        path = tmp_path / "examples.csv"
        path.write_bytes("code,text\ninform,José is here\n".encode("cp1252"))
        with pytest.raises(ConfigError, match="examples.csv is not saved as UTF-8.*CSV UTF-8"):
            read_examples(path, CODEBOOK)

    def test_the_model_sees_them_but_never_ones_from_the_recording_it_codes(self, monkeypatch, tmp_path, stub):
        path = tmp_path / "examples.csv"
        pd.DataFrame({
            "code": ["inform", "question"], "speaker": ["B", "A"], "text": ["it is blue", "where is it?"],
            "before": ["A: what colour?", ""], "why": ["answers", ""], "recording_id": ["r2", "r1"],
        }).to_csv(path, index=False)
        monkeypatch.setattr(module, "project_recordings", lambda config: {"r1", "r2"})
        result = run_judge(monkeypatch, tmp_path, stub, n_samples=1, examples=path)
        system = stub.requests[0]["body"]["messages"][0]["content"]
        assert "as examples:\n- Before it, A: what colour?\n  B: it is blue\n  Code: inform. Why: answers\n" in system
        assert "where is it?" not in system
        assert any(warning.check == "llm_own_examples" and warning.message.startswith("1 of the examples") for warning in result.warnings)

    def test_an_example_from_a_recording_the_project_lacks_is_refused(self, monkeypatch, tmp_path, stub):
        # a spreadsheet saving r001 as 1 would let the recording's own answers through
        path = tmp_path / "examples.csv"
        pd.DataFrame({"code": ["inform", "inform"], "text": ["it is blue", "it is red"], "recording_id": ["1", ""]}).to_csv(path, index=False)
        monkeypatch.setattr(module, "project_recordings", lambda config: {"001"})
        with pytest.raises(CodebookError, match="recording_id 1 is no recording of this project"):
            run_judge(monkeypatch, tmp_path, stub, n_samples=1, examples=path)

    def test_editing_the_examples_codes_again(self, tmp_path):
        write_codebook(CODEBOOK, tmp_path / "acts.yaml")
        pd.DataFrame({"code": ["inform"], "text": ["it is red"]}).to_csv(tmp_path / "examples.csv", index=False)
        config = project_with(tmp_path, {"layers": ["A", "B"], "codebook": "acts.yaml", "llm": {"model": "tiny", "examples": "examples.csv"}})
        before = hash_extractor_config(resolve_config(config), "coding.judge")
        pd.DataFrame({"code": ["inform"], "text": ["it is blue"]}).to_csv(tmp_path / "examples.csv", index=False)
        assert hash_extractor_config(resolve_config(config), "coding.judge") != before

    def test_the_command_writes_a_table_for_coding_llm_examples(self, monkeypatch, tmp_path):
        write_codebook(CODEBOOK, tmp_path / "acts.yaml")
        config = project_with(tmp_path, {"layers": ["A", "B"], "codebook": "acts.yaml"})
        resolved = resolve_config(config)
        rows = self.CODED.assign(
            tier="acts", annotator="ann", layer="C", confidence=float("nan"), abstained=False, needs_review=False,
            group_id="r1", session_id=None, task=None, run=None, execution_id="e1", config_hash="h1",
        )
        write_annotations(coerce_frame(rows, ANNOTATION_SCHEMA, "annotations"), layout_for(resolved).imported_codes_path("r1"))
        monkeypatch.setattr(module, "load_transcript", transcript_of(TALK))
        out = tmp_path / "examples.csv"
        result = CliRunner().invoke(app, ["draw-examples", str(out), "--coder", "ann", "--per-code", "1", "-c", str(config)])
        assert result.exit_code == 0, result.output
        assert "question: 1 of 1" in result.output and "inform: 1 of 2" in result.output and "coded greeting" in result.output
        assert pd.read_csv(out)["code"].tolist() == ["question", "inform"]
        # a spreadsheet program reads the byte-order mark as UTF-8
        assert out.read_bytes().startswith(codecs.BOM_UTF8)


class TestAgainstItself:
    def test_each_answer_is_a_coder_of_its_own(self, tmp_path):
        config = project_with(tmp_path, {"layers": ["A", "B"]})
        resolved = resolve_config(config)
        layout = layout_for(resolved)
        rows = pd.DataFrame({
            "recording_id": "r1", "subject_id": "a", "tier": "acts", "t_start": [0.0, 2.0], "t_end": [1.0, 3.0],
            "label": ["inform", None], "annotator": "llm:vllm/tiny", "layer": "B", "confidence": [1.0, 0.5],
            "abstained": [False, False], "needs_review": [False, True], "group_id": "1", "session_id": None,
            "task": None, "run": None, "execution_id": "e1", "config_hash": "h1",
        })
        write_annotations(coerce_frame(rows, ANNOTATION_SCHEMA, "annotations"), layout.step_annotations_path("r1", "coding.judge"))
        samples = pd.DataFrame({
            "unit_id": ["u0", "u1", "u0", "u1"], "sample": [0, 0, 1, 1], "label": ["inform", "question", "inform", ABSTAIN],
            "reason": "", "subject_id": "a", "t_start": [0.0, 2.0, 0.0, 2.0], "t_end": [1.0, 3.0, 1.0, 3.0],
        })
        directory = layout.artifacts_dir("r1", "coding.judge")
        directory.mkdir(parents=True, exist_ok=True)
        samples.to_parquet(directory / "samples.parquet", index=False)

        answers = module.sample_annotations(resolved, ["r1"]).sort_values(["annotator", "t_start"])
        assert answers["annotator"].tolist() == ["llm:vllm/tiny#1"] * 2 + ["llm:vllm/tiny#2"] * 2
        assert answers["label"].fillna("-").tolist() == ["inform", "question", "inform", "-"]
        assert answers["abstained"].tolist() == [False, False, False, True]
        result = CliRunner().invoke(app, ["agreement", "-c", str(config), "--samples", "--tier", "acts", "--out", str(tmp_path / "agreement")])
        assert result.exit_code == 0, result.output
        assert "llm:vllm/tiny#2" in result.output
        assert {"words", "before"} <= set(pd.read_csv(tmp_path / "agreement" / "units.csv").columns)

    def test_a_person_s_decision_beside_the_model_s_code_is_not_an_answer(self, tmp_path):
        from macaw.store import _io

        self.test_each_answer_is_a_coder_of_its_own(tmp_path)
        resolved = resolve_config(tmp_path / "project.yaml")
        layout = layout_for(resolved)
        decided = read_annotations(layout.annotations_path("r1")).iloc[[1]].assign(
            label="question", annotator="anna", confidence=float("nan"), needs_review=False,
        )
        _io.write_file(coerce_frame(decided, ANNOTATION_SCHEMA, "annotations"), layout.reviewed_codes_path("r1"), ANNOTATION_SCHEMA, "annotations")

        answers = module.sample_annotations(resolved, ["r1"])
        assert sorted(answers["annotator"]) == ["llm:vllm/tiny#1"] * 2 + ["llm:vllm/tiny#2"] * 2


def test_the_unit_table_carries_what_was_said_and_the_line_before(monkeypatch):
    from macaw.coding.agreement import add_words
    from macaw.extractors.audio.content import asr

    monkeypatch.setattr(asr, "load_transcript", transcript_of(TALK))
    table = pd.DataFrame({
        "recording_id": "r1", "subject_id": ["mother", "child", "mother", "child"], "tier": "acts",
        "t_start": [0.0, 1.5, 4.0, 10.0], "t_end": [2.0, 3.0, 5.0, 11.0], "ann": ["question", "inform", "inform", "inform"],
    })
    out = add_words(None, table)
    assert list(out.columns) == ["recording_id", "subject_id", "tier", "t_start", "t_end", "words", "before", "ann"]
    assert out["words"].tolist() == ["where is it?", "it is red", "ok", ""]
    assert out["before"].tolist() == ["", "mother: where is it?", "child: it is red", "mother: ok"]


def test_a_codebook_too_long_for_the_models_context_stops_the_coding_after_one_request(monkeypatch, tmp_path):
    monkeypatch.setattr(module, "load_transcript", transcript_of(TALK))
    backend = CountingBackend(label_by_text_and_seed, context=50)
    kept = tmp_path / "answers.jsonl"
    with pytest.raises(LLMBackendError, match="OLLAMA_CONTEXT_LENGTH"):
        sample_labels(coding_units(PER_TRACK, RECORDING, "utterance"), CODEBOOK, backend, LLMSection(model="tiny", n_samples=3, batch_size=1), kept_at=kept)
    # the answer to a prompt the server may have cut is not kept for the next try
    assert len(backend.calls) == 1 and (not kept.is_file() or not kept.read_text(encoding="utf-8").strip())


def test_frames_counted_as_the_server_counts_them_stop_coding_whose_context_they_overrun(monkeypatch):
    monkeypatch.setattr(module, "load_transcript", transcript_of(TALK))
    lines = coding_units(PER_TRACK, RECORDING, "utterance")
    frames = {unit_id: [unit_id.encode()] * 4 for unit_id in ("u0", "u1", "u2")}
    cfg = LLMSection(model="tiny", n_samples=1, batch_size=1, think=False)
    fits = CountingBackend(label_by_text_and_seed, context=2048)
    sample_labels(lines, CODEBOOK, fits, cfg, frames=frames)
    # four frames a request at 768 tokens each leave the codebook at the front no room
    counted = CountingBackend(label_by_text_and_seed, context=2048, pictures_as=768)
    with pytest.raises(LLMBackendError, match="OLLAMA_CONTEXT_LENGTH"):
        sample_labels(lines, CODEBOOK, counted, cfg, frames=frames)
    assert len(fits.calls) == 3 and len(counted.calls) == 1


def test_an_ollama_model_named_without_its_tag_is_found_as_latest(monkeypatch):
    from macaw.coding.llm import backends as llm_backends

    listed = {"models": [{"name": "qwen3:latest", "model": "qwen3:latest", "context_length": 8192, "digest": "abcdef0123456789"}]}
    monkeypatch.setattr(llm_backends, "_get", lambda url: listed)
    backend = llm_backends.OllamaBackend(LLMSection(provider="ollama", model="qwen3"))
    assert backend.context_length() == 8192 and backend._served_version() == "qwen3@abcdef012345"
    assert llm_backends.OllamaBackend(LLMSection(provider="ollama", model="qwen3:8b")).context_length() is None
