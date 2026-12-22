"""Configuration dataclass for the NodeLoom SDK."""

import warnings
from dataclasses import dataclass, field
from typing import Optional
from urllib.parse import urlsplit


SDK_VERSION = "0.12.1"
SDK_LANGUAGE = "python"

DEFAULT_ENDPOINT = "https://api.nodeloom.io"
DEFAULT_BATCH_SIZE = 100
DEFAULT_FLUSH_INTERVAL = 5.0
DEFAULT_MAX_RETRIES = 3
DEFAULT_QUEUE_MAX_SIZE = 10000
DEFAULT_TIMEOUT = 10.0
# Control polling cadence. 0 disables the dedicated poll thread; the registry
# still updates from telemetry batch responses.
DEFAULT_CONTROL_POLL_INTERVAL = 60.0

# Hosts where plain HTTP never leaves the machine.
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


def _is_plaintext_remote(endpoint: str) -> bool:
    """Return True when ``endpoint`` would send secrets in plain text off the machine.

    HTTPS is always fine. Plain HTTP is only exempt when the host is exactly a
    loopback name or address, so ``http://localhost.example.com`` still counts.
    """
    try:
        parts = urlsplit(endpoint)
        host = (parts.hostname or "").lower()
    except ValueError:
        return True
    if parts.scheme.lower() == "https":
        return False
    return not (host in _LOOPBACK_HOSTS or host.endswith(".localhost"))


def warn_if_plaintext(endpoint: str, secret_name: str, stacklevel: int = 3) -> None:
    """Warn when ``endpoint`` is plain HTTP to a host other than this machine."""
    if endpoint and _is_plaintext_remote(endpoint):
        warnings.warn(
            f"NodeLoom endpoint '{endpoint}' does not use HTTPS. "
            f"{secret_name} will be sent in plaintext. Use HTTPS in production.",
            stacklevel=stacklevel,
        )


@dataclass(frozen=True)
class NodeLoomConfig:
    """Immutable configuration for the NodeLoom client.

    Attributes:
        api_key: API key for authentication (must start with "sdk_").
        endpoint: Base URL of the NodeLoom telemetry API.
        environment: Deployment environment label (e.g. "production", "staging").
        batch_size: Maximum number of events per batch request.
        flush_interval: Maximum seconds between batch flushes.
        max_retries: Number of retry attempts for failed requests.
        queue_max_size: Upper bound on the in-memory event queue.
        timeout: HTTP request timeout in seconds.
        enabled: Global kill switch. When False, no events are sent.
        control_poll_interval: Seconds between standalone control polls. The
            registry is also updated from every telemetry batch response, so
            polling is mostly useful for sparse-traffic agents. Set to 0 to
            disable.
    """

    api_key: str
    endpoint: str = DEFAULT_ENDPOINT
    environment: str = "production"
    batch_size: int = DEFAULT_BATCH_SIZE
    flush_interval: float = DEFAULT_FLUSH_INTERVAL
    max_retries: int = DEFAULT_MAX_RETRIES
    queue_max_size: int = DEFAULT_QUEUE_MAX_SIZE
    timeout: float = DEFAULT_TIMEOUT
    enabled: bool = True
    control_poll_interval: float = DEFAULT_CONTROL_POLL_INTERVAL

    def __repr__(self) -> str:
        masked_key = self.api_key[:6] + "***" if self.api_key and len(self.api_key) > 6 else "***"
        return (f"NodeLoomConfig(api_key='{masked_key}', endpoint='{self.endpoint}', "
                f"environment='{self.environment}')")

    def __post_init__(self) -> None:
        if not self.api_key:
            raise ValueError("api_key is required")
        warn_if_plaintext(self.endpoint, "API keys")
        if self.batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        if self.flush_interval <= 0:
            raise ValueError("flush_interval must be positive")
        if self.max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        if self.queue_max_size < 1:
            raise ValueError("queue_max_size must be at least 1")
        if self.timeout <= 0:
            raise ValueError("timeout must be positive")
        if self.control_poll_interval < 0:
            raise ValueError("control_poll_interval must be non-negative (0 disables polling)")
