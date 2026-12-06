"""Local and cloud are both first-class: some IRBs forbid uploading audio to third parties."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Hashable, Sequence, TypeVar

from macaw.coding.llm.prompts import PICTURE_MARK
from macaw.config.hashing import hash_value
from macaw.config.schema import LLMSection
from macaw.exceptions import BackendNotAvailableError, LLMBackendError
from macaw.extractors import get_backend, register_backend
from macaw.extractors.base import Backend

BACKEND_GROUP = "llm"

_RETRIES = 3
# a request that ran out of time is sent once more only: a second wait that long seldom ends otherwise
_TIMEOUT_RETRIES = 1
# the longest wait a refusing server's Retry-After is followed for
_MAX_RETRY_AFTER_S = 120
_PROBE_TIMEOUT_S = 5
_POLL_S = 0.5
# what Ollama counts a picture as when it drops the front of a prompt too long for its context
OLLAMA_PICTURE_TOKENS = 768

T = TypeVar("T")


@dataclass
class LLMResponse:
    text: str
    model: str
    prompt_tokens: int | None = None
    # generated in all, reasoning before the answer included
    completion_tokens: int | None = None
    reasoning_tokens: int | None = None
    cut_off: bool = False  # stopped at max_tokens, not at the end of the answer


class LLMBackend(Backend):
    name: str
    is_local: bool
    default_base_url: str
    takes_seed: bool = True
    # printed in the run plan; None for a server on the user's own machine
    reporting: str | None = None
    # printed in the run plan when several requests go at once: what the server needs for that
    at_once: str | None = None

    def __init__(self, cfg: LLMSection, *, settings: str = "coding.llm"):
        self.cfg = cfg
        self.settings = settings  # where the user set this up, for the messages
        self.base_url = (cfg.base_url or self.default_base_url).rstrip("/")
        self._seen_model: str | None = None

    @property
    def version(self) -> str:
        return self.model_version()

    def key_version(self) -> str:
        # the model is named in the settings; what a server holds under that name is asked only when it answers
        return ""

    def check_available(self) -> None:
        if not self.cfg.model:
            raise BackendNotAvailableError(
                f"{self.settings}.model is not set. Name the model as {self.name} knows it "
                "(for example the tag `ollama list` shows)."
            )
        if self.cfg.think is not None and not self._think_fields(self.cfg.think):
            raise BackendNotAvailableError(
                f"{self.settings}.think is for a model served on your own machine (ollama, vllm, llamacpp); leave it null for {self.name}."
            )

    # called from several threads at once when concurrency is above 1: nothing of one request is kept on the instance
    def complete(self, system: str, user: str, *, seed: int | None = None, images: Sequence[bytes] = ()) -> LLMResponse:
        """images are JPEG pictures for a model that reads them: each in place of a picture mark in user where it holds one
        for each, else where the backend puts them (after the text on OpenAI-compatible servers, before it for Anthropic)."""
        raise NotImplementedError

    def reads_pictures(self) -> bool | None:
        """Whether the model reads pictures; None where the server does not say."""
        return None

    def loaded(self) -> bool:
        """Whether a request would be answered without loading the model first."""
        return False

    def picture_tokens(self, picture: bytes) -> int | None:
        """Tokens one such picture takes in a request; None where the server does not count them."""
        return None

    def counts_picture_as(self) -> int | None:
        """Tokens the server counts each picture as when it decides how much of a long prompt to keep; None where it does not."""
        return None

    def _think_fields(self, think: bool) -> dict:
        """What the request carries to turn reasoning before the answer on or off; empty where the server has no switch."""
        return {}

    def model_version(self) -> str:
        return self._seen_model or str(self.cfg.model)

    def key_model(self) -> str:
        # the name asked for, not the dated one a hosted service answers with, so a kept answer is found before any request
        return str(self.cfg.model)

    def context_length(self) -> int | None:
        """Tokens the loaded model reads at most, prompt and answer together; None where the server does not say."""
        return None

    def _post(self, url: str, body: dict, headers: dict[str, str]) -> dict:
        data = json.dumps(body).encode("utf-8")
        for attempt in range(_RETRIES + 1):
            pause = float(2**attempt)
            request = urllib.request.Request(
                url, data=data, headers={"Content-Type": "application/json", **headers}, method="POST"
            )
            try:
                with urllib.request.urlopen(request, timeout=self.cfg.timeout_s) as response:
                    return json.loads(response.read().decode("utf-8"))
            except urllib.error.HTTPError as error:
                detail = error.read().decode("utf-8", errors="replace")[:500]
                if (error.code != 429 and error.code < 500) or attempt == _RETRIES:
                    raise LLMBackendError(f"{self.name} answered {error.code} at {url}: {detail}") from None
                pause = retry_after(error.headers, pause)
            except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
                if _timed_out(error) and attempt >= _TIMEOUT_RETRIES:
                    raise LLMBackendError(
                        f"{self.name} at {url} sent no whole answer within {self.cfg.timeout_s} s, tried {attempt + 1} times. A model "
                        "that reasons before it answers, several requests at once and a queue on the server each take longer: "
                        f"raise {self.settings}.timeout_s."
                    ) from None
                if attempt == _RETRIES:
                    raise LLMBackendError(
                        f"{self.name} at {url} did not answer after {_RETRIES + 1} tries: {error}"
                    ) from None
            time.sleep(pause)
        raise AssertionError("unreachable")


def _timed_out(error: BaseException) -> bool:
    return isinstance(error, TimeoutError) or isinstance(getattr(error, "reason", None), TimeoutError)


def reasoning_tokens(reported, generated, reasoning: str, text: str) -> int | None:
    """Tokens spent reasoning: the server's count, else the generated ones shared out by the length of the reasoning it sent back."""
    if reported is not None:
        return int(reported)
    if generated is None or not reasoning:
        return None
    return round(generated * len(reasoning) / (len(reasoning) + len(text)))


def retry_after(headers, otherwise: float) -> float:
    """The wait a server that refused asks for, in retry-after-ms or Retry-After (seconds or a date), within limits."""
    from datetime import datetime, timezone
    from email.utils import parsedate_to_datetime

    if headers is None:
        return otherwise
    for name, scale in (("retry-after-ms", 0.001), ("retry-after", 1.0)):
        value = headers.get(name)
        if not value:
            continue
        try:
            seconds = float(value) * scale
        except ValueError:
            try:
                seconds = (parsedate_to_datetime(value) - datetime.now(timezone.utc)).total_seconds()
            except (TypeError, ValueError):
                continue
        return min(max(seconds, 0.0), _MAX_RETRY_AFTER_S)
    return otherwise


def _get(url: str, headers: dict[str, str] | None = None, timeout: float = _PROBE_TIMEOUT_S) -> dict:
    request = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


_RATE_LIMITS = (
    "The provider's rate limits apply: a refused request waits as long as the provider asks (up to two minutes) and is tried "
    "again up to three times before it stops the step."
)


class KeptAnswers:
    """The answers of a step that has not finished, written as each comes, so that its next try asks only for the rest."""

    def __init__(self, path: Path | None):
        self.path = path
        self._lock = threading.Lock()
        self._found: dict[str, dict] = {}
        if path is not None and path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    entry = json.loads(line)
                except ValueError:
                    # the line being written when the run stopped
                    continue
                self._found[entry.pop("key")] = entry

    def get(self, key: str | None) -> dict | None:
        return self._found.get(key)

    def keep(self, key: str | None, entry: dict) -> None:
        if self.path is None:
            return
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps({"key": key, **entry}, ensure_ascii=False) + "\n")


def request_key(
    backend: LLMBackend, cfg: LLMSection, system: str, user: str, sample: int, seed: int | None, images: Sequence[bytes] = (),
) -> str:
    """Everything an answer depends on; the same key is the same question to the same model."""
    return hash_value({
        "provider": backend.name, "model": backend.key_model(), "temperature": cfg.temperature, "max_tokens": cfg.max_tokens,
        # a picture's file name never reaches the model, which is sent the picture in its place
        "think": cfg.think, "system": system, "user": PICTURE_MARK.sub("<frame>", user), "sample": sample, "seed": seed,
        "images": [hashlib.sha256(image).hexdigest() for image in images],
    })


def run_in_order(
    jobs: Sequence[Callable[[], T]], concurrency: int, *, after_first: Callable[[], None] | None = None,
    together: Sequence[Hashable] | None = None,
) -> list[T]:
    """Each job's result in the order of jobs, at most concurrency under way at once; the first runs alone, then after_first.
    Jobs with the same together key, such as the samples of one prompt, run one after another in their order, so that a
    server can reuse what it read for the one before; those of the first job's key come next."""
    results = [job() for job in jobs[:1]]
    if results and after_first is not None:
        after_first()
    keys = together if together is not None else range(len(jobs))
    groups: dict[Hashable, list[int]] = {keys[0]: []} if jobs else {}
    for index in range(1, len(jobs)):
        groups.setdefault(keys[index], []).append(index)
    lined = [indices for indices in groups.values() if indices]
    done: dict[int, T] = {}
    if concurrency <= 1 or len(lined) <= 1:
        for index in (index for indices in lined for index in indices):
            done[index] = jobs[index]()
        return results + [done[index] for index in range(1, len(jobs))]
    stopped = threading.Event()
    failures: list[BaseException] = []

    def in_turn(indices: list[int]) -> None:
        for index in indices:
            # once a job has failed, those not yet started stay unstarted
            if stopped.is_set():
                return
            try:
                done[index] = jobs[index]()
            except BaseException as error:
                failures.append(error)
                stopped.set()
                return

    pool = ThreadPoolExecutor(max_workers=min(concurrency, len(lined)))
    try:
        futures = [pool.submit(in_turn, indices) for indices in lined]
        # in short waits: one without an end cannot be interrupted from the keyboard on Windows
        while wait(futures, timeout=_POLL_S).not_done:
            pass
    finally:
        stopped.set()
        pool.shutdown(wait=True, cancel_futures=True)
    if failures:
        raise failures[0]
    return results + [done[index] for index in range(1, len(jobs))]


def concurrency_params(cfg: LLMSection) -> dict:
    """Kept with the results where requests went at once, as a seed then no longer fixes the answers."""
    return {"concurrency": cfg.concurrency} if cfg.concurrency > 1 else {}


def seed_caveat(backend: LLMBackend, cfg: LLMSection) -> str | None:
    if cfg.concurrency <= 1 or not backend.takes_seed:
        return None
    return (
        f"coding.llm.concurrency is {cfg.concurrency}: a server may answer requests sent at once as one batch, so a rerun with "
        "the same seed can give other answers."
    )


def concurrency_notice(step: str, backend: LLMBackend, cfg: LLMSection, n_workers: int) -> str | None:
    if cfg.concurrency <= 1:
        return None
    total = cfg.concurrency * max(n_workers, 1)
    return (
        f"{step} keeps {cfg.concurrency} requests under way per recording, up to {total} in all with {max(n_workers, 1)} tasks "
        f"side by side (run -j). {backend.at_once or ''}"
    ).strip()


class OpenAICompatibleBackend(LLMBackend):
    """The chat completions protocol that Ollama, vLLM, llama.cpp and OpenAI all speak."""

    api_key_variable: str | None = None
    max_tokens_field = "max_tokens"

    def __init__(self, cfg: LLMSection, *, settings: str = "coding.llm"):
        super().__init__(cfg, settings=settings)
        # a server's own address, as people give it, serves this protocol under /v1
        if self.is_local and urllib.parse.urlsplit(self.base_url).path in ("", "/"):
            self.base_url = f"{self.base_url}/v1"

    def _headers(self) -> dict[str, str]:
        key = os.environ.get(self.api_key_variable or "", "")
        return {"Authorization": f"Bearer {key}"} if key else {}

    def check_available(self) -> None:
        super().check_available()
        if not self.is_local:
            if not os.environ.get(self.api_key_variable or ""):
                raise BackendNotAvailableError(
                    f"{self.name} needs an API key in the environment variable {self.api_key_variable}. "
                    "Keys are never read from project.yaml, which is archived with the outputs."
                )
            return
        try:
            listed = _get(f"{self.base_url}/models", self._headers()).get("data") or []
        except urllib.error.HTTPError as error:
            raise BackendNotAvailableError(
                f"A server answers at {self.base_url}, but not as {self.name} serves its models: {self.base_url}/models gave "
                f"{error}. Set {self.settings}.base_url to the server's address, such as {self.default_base_url}."
            ) from None
        except (urllib.error.URLError, TimeoutError, ConnectionError, ValueError) as error:
            raise BackendNotAvailableError(
                f"No {self.name} server answering at {self.base_url} ({error}). Start it first, "
                f"or set {self.settings}.base_url to where it listens."
            ) from None
        served = [str(entry.get("id")) for entry in listed if isinstance(entry, dict) and entry.get("id")]
        if not self._serves(served):
            raise BackendNotAvailableError(
                f"The {self.name} server at {self.base_url} has no model {self.cfg.model} ({self.settings}.model); "
                f"it has {', '.join(served) or 'none'}. {self.fetch_hint}"
            )

    fetch_hint = "Start the server with that model, or name one it has."

    def _serves(self, served: list[str]) -> bool:
        return not served or self.cfg.model in served

    def complete(self, system: str, user: str, *, seed: int | None = None, images: Sequence[bytes] = ()) -> LLMResponse:
        content = user if not images else [
            {"type": "text", "text": part} if isinstance(part, str)
            else {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{_base64(part)}"}}
            for part in in_order(user, images)
        ]
        body = {
            "model": self.cfg.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}],
            "temperature": self.cfg.temperature,
            self.max_tokens_field: self.cfg.max_tokens,
            "response_format": {"type": "json_object"},
        }
        if seed is not None:
            body["seed"] = seed
        if self.cfg.think is not None:
            body.update(self._think_fields(self.cfg.think))
        answer = self._post(f"{self.base_url}/chat/completions", body, self._headers())
        try:
            choice = answer["choices"][0]
            text = choice["message"]["content"] or ""
            reasoning = choice["message"].get("reasoning") or choice["message"].get("reasoning_content") or ""
        except (KeyError, IndexError, TypeError, AttributeError):
            raise LLMBackendError(f"{self.name} returned no message: {str(answer)[:300]}") from None
        usage = answer.get("usage") or {}
        counted = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
        self._seen_model = answer.get("model") or self._seen_model
        return LLMResponse(
            text=text,
            model=self.model_version(),
            cut_off=choice.get("finish_reason") == "length",
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            reasoning_tokens=reasoning_tokens(counted, usage.get("completion_tokens"), reasoning, text),
        )

    def loaded(self) -> bool:
        if not self.is_local:
            return False
        try:
            listed = _get(f"{self.base_url}/models", self._headers()).get("data") or []
        except (urllib.error.URLError, TimeoutError, ConnectionError, ValueError):
            return False
        return self._serves([str(entry.get("id")) for entry in listed if isinstance(entry, dict) and entry.get("id")])

    def picture_tokens(self, picture: bytes) -> int | None:
        counted = []
        for images in ((), (picture,)):
            content = "Say ok." if not images else [
                {"type": "text", "text": "Say ok."}, {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{_base64(picture)}"}},
            ]
            body = {"model": self.cfg.model, "messages": [{"role": "user", "content": content}], self.max_tokens_field: 1}
            counted.append((self._post(f"{self.base_url}/chat/completions", body, self._headers()).get("usage") or {}).get("prompt_tokens"))
        return counted[1] - counted[0] if None not in counted else None

    def model_version(self) -> str:
        if not self.is_local:
            return super().model_version()
        # a server on this machine is asked once, not with every answer
        if self._served is None:
            self._served = self._served_version()
        return self._served

    def key_model(self) -> str:
        return self.model_version() if self.is_local else super().key_model()

    _served: str | None = None

    def _served_version(self) -> str:
        try:
            listed = _get(f"{self.base_url}/models", self._headers()).get("data") or []
        except (urllib.error.URLError, TimeoutError, ConnectionError, ValueError):
            return str(self.cfg.model)
        for entry in listed:
            if entry.get("id") == self.cfg.model:
                return str(entry.get("id"))
        return str(self.cfg.model)


@register_backend(BACKEND_GROUP)
class OllamaBackend(OpenAICompatibleBackend):
    name = "ollama"
    is_local = True
    # 127.0.0.1, not localhost: Windows tries ::1 first and waits on each refused connection before it falls back
    default_base_url = "http://127.0.0.1:11434/v1"

    fetch_hint = "Fetch it with `ollama pull`, or name one it has."
    at_once = (
        "Ollama answers that many at once only when started with OLLAMA_NUM_PARALLEL at or above it, and the rest wait in "
        "its queue; each takes a context of its own, so the model needs more memory."
    )

    def _serves(self, served: list[str]) -> bool:
        return any(self._is_mine(name) for name in served)

    def _is_mine(self, name: str | None) -> bool:
        return bool(name) and _tagged(str(name)) == _tagged(str(self.cfg.model))

    def _think_fields(self, think: bool) -> dict:
        # its chat completions endpoint reads reasoning_effort and ignores a think field
        return {"reasoning_effort": "medium" if think else "none"}

    def reads_pictures(self) -> bool | None:
        shown = self._shown()
        listed = shown.get("capabilities") if shown is not None else None
        return "vision" in listed if isinstance(listed, list) else None

    def counts_picture_as(self) -> int | None:
        # only a model with a vision projector of its own has its pictures counted
        shown = self._shown()
        return OLLAMA_PICTURE_TOKENS if shown is None or shown.get("projector_info") else None

    def _shown(self) -> dict | None:
        try:
            return self._post(f"{self.base_url.removesuffix('/v1')}/api/show", {"model": self.cfg.model}, {})
        except LLMBackendError:
            return None

    def loaded(self) -> bool:
        try:
            listed = _get(f"{self.base_url.removesuffix('/v1')}/api/ps").get("models") or []
        except (urllib.error.URLError, TimeoutError, ConnectionError, ValueError):
            return False
        return any(self._is_mine(entry.get("name")) or self._is_mine(entry.get("model")) for entry in listed)

    def context_length(self) -> int | None:
        # it cuts a longer prompt from the front without saying so; only a loaded model is listed
        try:
            loaded = _get(f"{self.base_url.removesuffix('/v1')}/api/ps").get("models") or []
        except (urllib.error.URLError, TimeoutError, ConnectionError, ValueError):
            return None
        for entry in loaded:
            if (self._is_mine(entry.get("name")) or self._is_mine(entry.get("model"))) and entry.get("context_length"):
                return int(entry["context_length"])
        return None

    def _served_version(self) -> str:
        # the tag can be pulled again with other weights; the digest cannot
        root = self.base_url.removesuffix("/v1")
        try:
            listed = _get(f"{root}/api/tags").get("models") or []
        except (urllib.error.URLError, TimeoutError, ConnectionError, ValueError):
            return str(self.cfg.model)
        for entry in listed:
            if self._is_mine(entry.get("name")) or self._is_mine(entry.get("model")):
                return f"{self.cfg.model}@{entry.get('digest', '')[:12]}"
        return str(self.cfg.model)


def _tagged(model: str) -> str:
    # to Ollama a tag left out means latest
    return model if ":" in model else f"{model}:latest"


@register_backend(BACKEND_GROUP)
class VLLMBackend(OpenAICompatibleBackend):
    name = "vllm"
    is_local = True
    default_base_url = "http://127.0.0.1:8000/v1"

    def _think_fields(self, think: bool) -> dict:
        return {"chat_template_kwargs": {"enable_thinking": think}}


@register_backend(BACKEND_GROUP)
class LlamaCppBackend(OpenAICompatibleBackend):
    name = "llamacpp"
    is_local = True
    default_base_url = "http://127.0.0.1:8080/v1"
    at_once = (
        "llama.cpp's server answers that many at once only when started with --parallel at or above it, and the rest wait; "
        "its context (-c) can then be shared among the requests, so it needs to hold all of them."
    )

    def _serves(self, served: list[str]) -> bool:
        # it answers with the model it was started with, whatever the request names
        return True

    def _think_fields(self, think: bool) -> dict:
        return {"chat_template_kwargs": {"enable_thinking": think}}


@register_backend(BACKEND_GROUP)
class OpenAIBackend(OpenAICompatibleBackend):
    name = "openai"
    is_local = False
    default_base_url = "https://api.openai.com/v1"
    api_key_variable = "OPENAI_API_KEY"
    # its models that reason first refuse max_tokens; every model takes this
    max_tokens_field = "max_completion_tokens"
    reporting = (
        "coding.llm.provider openai: the transcript text, speaker letters and times are sent to "
        "OpenAI's servers. Whether that is allowed is for your ethics approval to say."
    )
    at_once = _RATE_LIMITS

    def _post(self, url: str, body: dict, headers: dict[str, str]) -> dict:
        try:
            return super()._post(url, body, headers)
        except LLMBackendError as error:
            if "temperature" not in str(error):
                raise
            raise LLMBackendError(
                f"{error}\nA model that reasons before it answers takes only its own temperature: set {self.settings}.temperature to 1."
            ) from None


@register_backend(BACKEND_GROUP)
class AnthropicBackend(LLMBackend):
    name = "anthropic"
    is_local = False
    default_base_url = "https://api.anthropic.com/v1"
    takes_seed = False
    reporting = (
        "coding.llm.provider anthropic: the transcript text, speaker letters and times are sent to "
        "Anthropic's servers. Whether that is allowed is for your ethics approval to say."
    )
    at_once = _RATE_LIMITS

    def check_available(self) -> None:
        super().check_available()
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise BackendNotAvailableError(
                "anthropic needs an API key in the environment variable ANTHROPIC_API_KEY. "
                "Keys are never read from project.yaml, which is archived with the outputs."
            )

    def complete(self, system: str, user: str, *, seed: int | None = None, images: Sequence[bytes] = ()) -> LLMResponse:
        marked = len(PICTURE_MARK.findall(user)) == len(images)
        content = user if not images else [
            {"type": "text", "text": part} if isinstance(part, str)
            else {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": _base64(part)}}
            for part in (in_order(user, images) if marked else [*images, user])
        ]
        body = {
            "model": self.cfg.model,
            "system": system,
            "messages": [{"role": "user", "content": content}],
            "temperature": self.cfg.temperature,
            "max_tokens": self.cfg.max_tokens,
        }
        headers = {"x-api-key": os.environ.get("ANTHROPIC_API_KEY", ""), "anthropic-version": "2023-06-01"}
        answer = self._post(f"{self.base_url}/messages", body, headers)
        parts = [part.get("text", "") for part in answer.get("content") or [] if part.get("type") == "text"]
        cut_off = answer.get("stop_reason") == "max_tokens"
        if not parts and not cut_off:
            raise LLMBackendError(f"anthropic returned no text: {str(answer)[:300]}")
        usage = answer.get("usage") or {}
        self._seen_model = answer.get("model") or self._seen_model
        return LLMResponse(
            text="".join(parts),
            model=self.model_version(),
            cut_off=cut_off,
            prompt_tokens=usage.get("input_tokens"),
            completion_tokens=usage.get("output_tokens"),
        )


def resolve_llm_backend(cfg: LLMSection, *, settings: str = "coding.llm") -> LLMBackend:
    return get_backend(BACKEND_GROUP, cfg.provider)(cfg, settings=settings)


def in_order(user: str, images: Sequence[bytes]) -> list[str | bytes]:
    """The text and pictures of a request in the order sent: each picture where user marks one, or all after the text."""
    pieces = PICTURE_MARK.split(user)
    if len(pieces) // 2 != len(images):
        return [user, *images]
    out: list[str | bytes] = []
    for index, piece in enumerate(pieces):
        if index % 2:
            out.append(images[index // 2])
        elif piece.strip():
            out.append(piece)
    return out


def _base64(image: bytes) -> str:
    return base64.b64encode(image).decode("ascii")
