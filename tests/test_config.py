"""Tests for the plain-HTTP warning on the telemetry endpoint."""

import warnings

import pytest

from nodeloom.config import NodeLoomConfig


@pytest.mark.parametrize("endpoint", [
    "http://api.example.com",
    "http://localhost.example.com",
    "http://127.0.0.1.nip.io",
    "http://example.com/?next=localhost",
    "http://evil-localhost.com",
])
def test_warns_for_plain_http_to_another_machine(endpoint):
    with pytest.warns(UserWarning, match="does not use HTTPS") as caught:
        NodeLoomConfig(api_key="sdk_secret_value", endpoint=endpoint)
    assert all("sdk_secret_value" not in str(w.message) for w in caught)


@pytest.mark.parametrize("endpoint", [
    "https://api.nodeloom.io",
    "HTTPS://api.nodeloom.io",
    "http://localhost",
    "http://localhost:8080/base",
    "http://127.0.0.1:8080",
    "http://[::1]:8080",
    "http://app.localhost",
])
def test_no_warning_for_https_or_this_machine(endpoint):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        NodeLoomConfig(api_key="sdk_test", endpoint=endpoint)
