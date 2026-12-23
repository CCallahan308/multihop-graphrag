"""Optional Kev hop check (https://github.com/jaredpalmer/kev).

After each graph hop the retriever can ask a Kev server one Noul (yes/no)
question: does the evidence gathered so far answer the question? When the
probability reaches the threshold the retriever stops; otherwise it expands
one more hop, up to three.

Kev is not on PyPI and Kev-4B needs a GPU, so this module only speaks HTTP to
a server you run yourself. No retries. If Kev is unreachable or returns
something unusable, the retriever falls back to the fixed three-hop search
and marks the result ``hop_check_status="unavailable"``.
"""

from __future__ import annotations

import json
import math
import os
import socket
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

MAX_PASSAGES = 8
MAX_PASSAGE_CHARS = 1200
MAX_RESPONSE_BYTES = 1_000_000


class KevUnavailable(RuntimeError):
    """Kev could not be reached or returned something unusable."""


@dataclass(frozen=True)
class KevSettings:
    url: str = "http://127.0.0.1:8009"
    api_key: Optional[str] = None
    timeout_s: float = 10.0

    def __post_init__(self) -> None:
        if not self.url.startswith(("http://", "https://")):
            raise ValueError("KEV_URL must start with http:// or https://")
        if isinstance(self.timeout_s, bool) or not math.isfinite(self.timeout_s) or not 0.1 <= self.timeout_s <= 120.0:
            raise ValueError("KEV_TIMEOUT_S must be between 0.1 and 120 seconds")

    @classmethod
    def from_env(cls) -> "KevSettings":
        raw_timeout = os.getenv("KEV_TIMEOUT_S", "10")
        try:
            timeout = float(raw_timeout)
        except ValueError:
            raise ValueError("KEV_TIMEOUT_S must be a number") from None
        return cls(
            url=os.getenv("KEV_URL", "http://127.0.0.1:8009").rstrip("/"),
            api_key=os.getenv("KEV_API_KEY") or None,
            timeout_s=timeout,
        )


def validate_threshold(value: float) -> float:
    """Accept a finite probability in [0, 1]."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError("hop threshold must be a number between 0 and 1")
    return float(value)


class KevClient:
    """Minimal client for Kev's ``/v1/systemone`` endpoint."""

    def __init__(self, settings: KevSettings, opener: Callable = urllib.request.urlopen) -> None:
        self.settings = settings
        self._open = opener
        self.calls = 0

    def _ask(self, state: str, questions: dict) -> dict:
        body = json.dumps({"state": state, "model": "kev-latest", "questions": questions}).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.settings.api_key:
            headers["Authorization"] = f"Bearer {self.settings.api_key}"
        request = urllib.request.Request(
            f"{self.settings.url}/v1/systemone", data=body, headers=headers, method="POST"
        )
        self.calls += 1
        try:
            with self._open(request, timeout=self.settings.timeout_s) as response:
                payload = json.loads(response.read(MAX_RESPONSE_BYTES).decode("utf-8"))
        except urllib.error.HTTPError as error:
            # Status code only: the error body could echo request content.
            raise KevUnavailable(f"Kev request failed: HTTP {error.code}") from None
        except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError, OSError, ValueError) as error:
            raise KevUnavailable(f"Kev request failed: {type(error).__name__}") from None
        answers = payload.get("answers") if isinstance(payload, dict) else None
        if not isinstance(answers, dict):
            raise KevUnavailable("Kev response has no answers")
        probabilities = {}
        for qid in questions:
            answer = answers.get(qid)
            value = answer.get("noul") if isinstance(answer, dict) else None
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 <= float(value) <= 1.0:
                raise KevUnavailable(f"Kev answer for {qid} is not a probability")
            probabilities[qid] = float(value)
        return probabilities

    def evidence_answers(self, question: str, passages: Sequence[str]) -> float:
        """Probability that the passages already answer the question."""
        shown = [passage[:MAX_PASSAGE_CHARS] for passage in list(passages)[:MAX_PASSAGES]]
        evidence = "\n\n".join(f"Passage {i + 1}:\n{p}" for i, p in enumerate(shown)) or "(no evidence yet)"
        state = f"Question: {question}\n\nEvidence so far:\n{evidence}"
        return self._ask(state, {"answered": {
            "type": "noul",
            "instructions": "Does this evidence answer the question, including every step it depends on?",
            "criteria": {
                "true": "Every fact needed to reach the answer is stated in the evidence.",
                "false": "At least one step toward the answer is missing from the evidence.",
            },
        }})["answered"]
