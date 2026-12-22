"""Tests for asking before something is done, against a small local server."""

import json
import threading
from datetime import date
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
import requests

import nodeloom
from nodeloom import ApiError, PassClient

ID = "0b9f0c5e-0000-4000-8000-000000000001"


def answer(status, **more):
    return 200, {"id": ID, "status": status, "message": "", "comment": None, **more}


@pytest.fixture
def server(monkeypatch):
    """Gives the prepared answers in order and keeps what was asked."""
    class Handler(BaseHTTPRequestHandler):
        answers, asked, pauses = [], [], []

        def handle_one(self):
            length = int(self.headers.get("Content-Length") or 0)
            Handler.asked.append((self.command, self.path, self.headers["Authorization"], json.loads(self.rfile.read(length) or "null")))
            status, body = Handler.answers.pop(0)
            self.send_response(status)
            if status == 302:
                self.send_header("Location", "/elsewhere")
            self.end_headers()
            self.wfile.write(body if isinstance(body, bytes) else json.dumps(body).encode())

        do_GET = do_POST = handle_one

        def log_message(self, *args):
            pass

    running = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=running.serve_forever, daemon=True).start()
    monkeypatch.setenv("NODELOOM_PASS", "nlp_test")
    monkeypatch.setenv("NODELOOM_ENDPOINT", f"http://127.0.0.1:{running.server_port}/")

    monkeypatch.setattr("nodeloom.approvals.time.sleep", Handler.pauses.append)
    yield Handler
    running.shutdown()
    running.server_close()


def test_waits_for_the_person_and_says_yes(server):
    server.answers[:] = [answer("waiting"), answer("waiting"), answer("approved", comment="Fine")]
    result = nodeloom.ask("send_payment", amount=Decimal("4200"), recipient="ACME", due=date(2026, 12, 24))
    assert result and result.approved and result.comment == "Fine"
    method, path, auth, body = server.asked[0]
    assert (method, path, auth) == ("POST", "/gw/ask", "Bearer nlp_test")
    assert body["action"] == "send_payment"
    assert body["details"] == {"amount": 4200, "recipient": "ACME", "due": "2026-12-24"}
    assert len(body["key"]) == 36
    assert server.asked[1][:2] == ("GET", f"/gw/ask/{ID}?wait=45")


@pytest.mark.parametrize("status", ["refused", "expired"])
def test_anything_else_is_no_yes(server, status):
    server.answers[:] = [answer(status, message="No")]
    result = nodeloom.ask("send_payment")
    assert not result and not result.approved and result.message == "No"


def test_stops_waiting_after_the_timeout(server):
    server.answers[:] = [answer("waiting")]
    assert nodeloom.ask("send_payment", timeout=0).status == "waiting"
    assert len(server.asked) == 1


def test_asks_again_with_the_same_key_after_a_problem(server):
    server.answers[:] = [(503, {}), (429, {}), answer("approved")]
    assert nodeloom.ask("send_payment", {"key": "in the details"}, key="order-7")
    assert [call[3]["key"] for call in server.asked] == ["order-7"] * 3
    assert server.asked[0][3]["details"] == {"key": "in the details"}
    assert server.pauses == [1, 2]


def test_every_question_is_its_own(server):
    server.answers[:] = [answer("approved"), answer("approved")]
    nodeloom.ask("send_payment", amount=1)
    nodeloom.ask("send_payment", amount=1)
    assert server.asked[0][3]["key"] != server.asked[1][3]["key"]


@pytest.mark.parametrize("reply", [(403, {"error": {"message": "This pass was stopped."}}), (200, {"status": "sure"}), (200, b"<html>"), (200, {"status": "waiting"}), (302, {})])
def test_raises_when_there_is_no_clear_answer(server, reply):
    server.answers[:] = [reply]
    with pytest.raises(ApiError) as problem:
        nodeloom.ask("send_payment")
    assert len(server.asked) == 1
    if reply[0] == 403:
        assert "This pass was stopped." in str(problem.value)


def test_raises_when_nodeloom_cannot_be_reached(server):
    with pytest.raises(requests.ConnectionError):
        PassClient("nlp_test", "http://127.0.0.1:1").ask("send_payment")


def test_needs_a_pass(monkeypatch):
    monkeypatch.delenv("NODELOOM_PASS", raising=False)
    with pytest.raises(ValueError, match="NODELOOM_PASS"):
        nodeloom.ask("send_payment")


def test_refuses_details_it_cannot_write(server):
    with pytest.raises(TypeError, match="object"):
        nodeloom.ask("send_payment", what=object())
    with pytest.raises(ValueError):
        nodeloom.ask("send_payment", amount=float("nan"))
    assert server.asked == []


def test_puts_the_id_into_the_follow_up_address_as_one_part(server):
    odd = "a/b?c#d"
    server.answers[:] = [(200, {"id": odd, "status": "waiting", "message": ""}), answer("approved")]
    assert nodeloom.ask("send_payment")
    assert server.asked[1][:2] == ("GET", "/gw/ask/a%2Fb%3Fc%23d?wait=45")


@pytest.mark.parametrize("endpoint", [
    "http://api.example.com",
    "http://localhost.example.com",
    "http://127.0.0.1.example.com",
    "http://example.com/localhost",
])
def test_warns_when_the_pass_would_travel_in_plain_text(monkeypatch, endpoint):
    monkeypatch.delenv("NODELOOM_ENDPOINT", raising=False)
    with pytest.warns(UserWarning, match="does not use HTTPS"):
        PassClient("nlp_test", endpoint)


@pytest.mark.parametrize("endpoint", [
    "https://api.example.com",
    "http://localhost:8080",
    "http://LOCALHOST",
    "http://127.0.0.1:8080",
    "http://[::1]:8080",
    "http://dev.localhost:3000",
])
def test_no_warning_for_https_or_this_machine(endpoint):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        PassClient("nlp_test", endpoint)


def test_warns_for_plain_http_from_the_environment(monkeypatch):
    monkeypatch.setenv("NODELOOM_PASS", "nlp_test")
    monkeypatch.setenv("NODELOOM_ENDPOINT", "http://nodeloom.internal")
    with pytest.warns(UserWarning, match="does not use HTTPS"):
        PassClient()
