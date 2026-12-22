"""Ask before doing something, such as sending a payment.

The rules of your team answer at once, or a person is asked in NodeLoom or
Slack. Anything other than a clear yes is not a yes: problems raise an error.
"""

import json
import os
import time
import uuid
from dataclasses import dataclass
from datetime import date, time as time_of_day
from decimal import Decimal
from typing import Any, Dict, Mapping, Optional
from urllib.parse import quote

import requests

from nodeloom.api import ApiError
from nodeloom.config import DEFAULT_ENDPOINT, warn_if_plaintext

_STATUSES = ("approved", "refused", "waiting", "expired")
# The server holds a question open this long, so an answer arrives at once.
_WAIT_SECONDS = 45
_READ_TIMEOUT = 75.0
_ASK_ATTEMPTS = 4
# A person may take hours, and the server may restart meanwhile.
_FOLLOW_ATTEMPTS = 10
_LONGEST_PAUSE = 30.0


@dataclass(frozen=True)
class Answer:
    """What was decided."""

    status: str
    """``approved``, ``refused``, ``expired`` (nobody decided in time) or
    ``waiting`` (your ``timeout`` ran out first)."""
    message: str = ""
    comment: Optional[str] = None
    """What the person wrote, if anything."""
    id: Optional[str] = None

    @property
    def approved(self) -> bool:
        return self.status == "approved"

    def __bool__(self) -> bool:
        return self.approved


class PassClient:
    """Asks with a pass (``nlp_...``). Safe to share between threads.

    Without arguments it reads ``NODELOOM_PASS`` and ``NODELOOM_ENDPOINT``.
    """

    def __init__(self, token: Optional[str] = None, endpoint: Optional[str] = None) -> None:
        token = token or os.environ.get("NODELOOM_PASS")
        if not token:
            raise ValueError("Set NODELOOM_PASS to a pass from NodeLoom, or hand it to PassClient.")
        self._headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
        base = (endpoint or os.environ.get("NODELOOM_ENDPOINT") or DEFAULT_ENDPOINT).rstrip("/")
        warn_if_plaintext(base, "The pass")
        self._url = base + "/gw/ask"

    def ask(self, action: str, details: Optional[Mapping[str, Any]] = None, /, *,
            key: Optional[str] = None, timeout: Optional[float] = None, **more: Any) -> Answer:
        """Ask whether ``action`` may be done, and wait for the answer.

        Args:
            action: A name like ``send_payment``. Rules for it start with ``app/``.
            details: What the person should know, and what policies look at.
                Can also be given as keyword arguments.
            key: Names this one question. Asking again with the same key
                returns to it instead of asking a second time, for example
                after a restart. Made up for you when left out.
            timeout: Seconds to wait for a person. Without it, waits until
                somebody decides or the request expires.

        Raises:
            ApiError: The question was not accepted, for example because the
                pass was stopped.
            requests.RequestException: NodeLoom could not be reached.
        """
        body = json.dumps({"action": action, "details": {**(details or {}), **more}, "key": key or str(uuid.uuid4())},
                          default=_plain, allow_nan=False)
        deadline = None if timeout is None else time.monotonic() + timeout
        answer = self._send("POST", self._url, body, None, _ASK_ATTEMPTS)
        while answer.status == "waiting":
            left = _WAIT_SECONDS if deadline is None else deadline - time.monotonic()
            if left <= 0:
                return answer
            started = time.monotonic()
            answer = self._send("GET", f"{self._url}/{quote(answer.id, safe='')}", None,
                                {"wait": min(_WAIT_SECONDS, max(1, int(left)))}, _FOLLOW_ATTEMPTS)
            if answer.status == "waiting" and time.monotonic() - started < 1:
                time.sleep(1)  # The server did not hold the question open
        return answer

    def _send(self, method: str, url: str, body: Optional[str], params: Optional[Dict[str, int]], attempts: int) -> Answer:
        for attempt in range(1, attempts + 1):
            pause = min(_LONGEST_PAUSE, 2.0 ** (attempt - 1))
            try:
                response = requests.request(method, url, data=body, params=params, headers=self._headers,
                                            timeout=(10.0, _READ_TIMEOUT), allow_redirects=False)
            except (requests.ConnectionError, requests.Timeout):
                if attempt == attempts:
                    raise
            else:
                if response.status_code == 200:
                    return _read(response)
                if attempt == attempts or not (response.status_code == 429 or response.status_code >= 500):
                    raise ApiError(response.status_code, _problem(response))
            time.sleep(pause)
        raise AssertionError("unreachable")


def ask(action: str, details: Optional[Mapping[str, Any]] = None, /, *,
        key: Optional[str] = None, timeout: Optional[float] = None, **more: Any) -> Answer:
    """Ask with the pass in ``NODELOOM_PASS``. See :meth:`PassClient.ask`.

    Example::

        if nodeloom.ask("send_payment", amount=4200, recipient="ACME"):
            send_payment(4200, "ACME")
    """
    return PassClient().ask(action, details, key=key, timeout=timeout, **more)


def _plain(value: Any) -> Any:
    if isinstance(value, Decimal):
        return int(value) if value == value.to_integral_value() else float(value)
    if isinstance(value, (date, time_of_day)):
        return value.isoformat()
    if isinstance(value, uuid.UUID):
        return str(value)
    raise TypeError(f"The details can't hold a {type(value).__name__}. Use text, numbers, lists or dicts.")


def _read(response: requests.Response) -> Answer:
    try:
        found = response.json()
    except ValueError:
        found = None
    if (not isinstance(found, dict) or found.get("status") not in _STATUSES
            or (found["status"] == "waiting" and not isinstance(found.get("id"), str))):
        raise ApiError(response.status_code, "This is not an answer from NodeLoom. Check NODELOOM_ENDPOINT.")
    return Answer(found["status"], found.get("message") or "", found.get("comment"), found.get("id"))


def _problem(response: requests.Response) -> str:
    try:
        error = response.json()["error"]
        return str(error["message"] if isinstance(error, dict) else error)
    except (ValueError, KeyError, TypeError):
        return response.reason or "The question was not accepted."
