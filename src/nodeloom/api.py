"""REST API client for NodeLoom.

SDK tokens can read, run guardrail checks and stop things.
They cannot change anything else, so an agent that is taken over cannot lift
its own limits. Use the NodeLoom app for changes.
"""

import time
import requests
from typing import Any, Dict, List, Optional
from urllib.parse import quote

from nodeloom.control import ControlRegistry


def _segment(value: str) -> str:
    """Encode one part of a URL path."""
    return quote(str(value), safe="")


class ApiClient:
    """HTTP client for the NodeLoom REST API.

    Uses the same SDK token and endpoint as the telemetry client.

    When a :class:`ControlRegistry` is supplied, ``check_guardrails`` updates
    it with any returned ``guardrailSessionId`` so subsequent traces can
    attach the id automatically (Phase 2 required-guardrail enforcement).
    """

    # requests has no default timeout; without one a slow or hung backend
    # would block every caller forever. Match the other SDKs (Go/Java/TS
    # all use 30s) so behavior is consistent across languages.
    DEFAULT_TIMEOUT_SECONDS = 30.0

    def __init__(self, api_key: str, endpoint: str = "https://api.nodeloom.io",
                 control_registry: Optional[ControlRegistry] = None,
                 request_timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS) -> None:
        self._api_key = api_key
        self._endpoint = endpoint.rstrip("/")
        self._control_registry = control_registry
        self._request_timeout_seconds = request_timeout_seconds
        self._session = requests.Session()
        self._session.headers.update({
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        })

    def request(
        self,
        method: str,
        path: str,
        body: Optional[Dict[str, Any]] = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> Any:
        """Make an authenticated API request.

        Args:
            method: HTTP method (usually GET)
            path: API path (e.g., "/api/credentials")
            body: Optional JSON request body
            params: Optional query parameters

        Returns:
            Parsed JSON response

        Raises:
            ApiError: If the request fails with a non-2xx status code
        """
        url = f"{self._endpoint}{path}"
        response = self._session.request(
            method=method,
            url=url,
            json=body,
            params=params,
            timeout=self._request_timeout_seconds,
        )
        if not response.ok:
            error_body = None
            try:
                error_body = response.json()
            except Exception:
                pass
            raise ApiError(
                status_code=response.status_code,
                message=error_body.get("error", response.text) if error_body else response.text,
                response=error_body,
            )
        if response.status_code == 204:
            return None
        return response.json()

    # ── Execution Operations ─────────────────────────────────────

    def list_executions(
        self,
        team_id: str,
        page: int = 0,
        size: int = 20,
        agent_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """List the agent runs of a team, or of one of its agents.

        Returns a page: the runs are in ``content``.
        """
        params: Dict[str, Any] = {"page": page, "size": size}
        if agent_id:
            params["agentId"] = agent_id
        return self.request("GET", f"/api/executions/team/{_segment(team_id)}", params=params)

    def get_execution(self, execution_id: str) -> Dict[str, Any]:
        """Get one agent run with its steps."""
        return self.request("GET", f"/api/executions/{_segment(execution_id)}")

    # ── Credential Operations ────────────────────────────────────

    def list_credentials(self, team_id: str) -> List[Dict[str, Any]]:
        """List the stored keys of a team. The keys themselves are never returned."""
        return self.request("GET", "/api/credentials", params={"teamId": team_id})

    # ── Guardrail Operations ────────────────────────────────────

    def check_guardrails(
        self,
        text: str,
        team_id: Optional[str] = None,
        detect_prompt_injection: bool = False,
        redact_pii: bool = False,
        filter_content: bool = False,
        apply_custom_rules: bool = False,
        detect_semantic_manipulation: bool = False,
        on_violation: str = "BLOCKED",
        agent_name: Optional[str] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """Run guardrail checks on text content.

        Args:
            text: Text content to check (required).
            team_id: Team ID. Optional when using SDK token auth — the backend
                infers the team from the token.
            detect_prompt_injection: Check for prompt injection attacks
            redact_pii: Detect and redact PII (emails, SSNs, etc.)
            filter_content: Filter harmful content
            apply_custom_rules: Apply team's custom guardrail rules
            detect_semantic_manipulation: Check semantic similarity against reference embeddings
            on_violation: Action on violation - "BLOCKED", "WARNED", or "LOGGED"
            agent_name: SDK agent name. Required to bind the returned
                guardrail session id to the agent for HARD-mode enforcement.
            **kwargs: Additional config options (injectionSensitivity, piiTypes, etc.)

        Returns:
            Dict with keys: passed (bool), violations (list), redactedContent (str),
            checks (list), guardrailSessionId (Optional[str]).
        """
        body: Dict[str, Any] = {"text": text, "onViolation": on_violation}
        if detect_prompt_injection:
            body["detectPromptInjection"] = True
        if redact_pii:
            body["redactPii"] = True
        if filter_content:
            body["filterContent"] = True
        if apply_custom_rules:
            body["applyCustomRules"] = True
        if detect_semantic_manipulation:
            body["detectSemanticManipulation"] = True
        if agent_name:
            body["agentName"] = agent_name
        body.update(kwargs)
        # Only include teamId when provided; SDK-token auth lets the backend
        # infer the team from the token so the caller can omit it.
        params = {"teamId": team_id} if team_id else None
        response = self.request("POST", "/api/guardrails/check", body=body, params=params)

        # Cache the guardrail session id (when present) so the next trace_start
        # can attach it for HARD-mode required-guardrail enforcement.
        if (
            self._control_registry is not None
            and isinstance(response, dict)
            and agent_name
        ):
            session_id = response.get("guardrailSessionId")
            if session_id:
                # The backend's TTL is also returned via control payloads; default
                # to 300s when we have no fresher value in the registry.
                state = self._control_registry.get(agent_name)
                ttl = state.guardrail_session_ttl_seconds or 300
                self._control_registry.record_guardrail_session(
                    agent_name, session_id, ttl, time.monotonic()
                )
        return response

    # ── Cost Operations ──────────────────────────────────────

    def get_costs(
        self,
        from_date: Optional[str] = None,
        to_date: Optional[str] = None,
        agent_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Get the cost summary of the team, or of one agent.

        ``from_date`` and ``to_date`` are ISO 8601 times with a time zone,
        for example ``2026-01-01T00:00:00Z``.
        """
        params: Dict[str, Any] = {}
        if from_date:
            params["from"] = from_date
        if to_date:
            params["to"] = to_date
        if agent_id:
            params["agentId"] = agent_id
        return self.request("GET", "/api/sdk/v1/costs", params=params)

    # ── Metrics Operations ───────────────────────────────────

    def get_metrics(
        self,
        name: Optional[str] = None,
        from_date: Optional[str] = None,
        to_date: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Get custom metrics, summed up. Times as in :meth:`get_costs`."""
        params: Dict[str, Any] = {}
        if name:
            params["name"] = name
        if from_date:
            params["from"] = from_date
        if to_date:
            params["to"] = to_date
        return self.request("GET", "/api/sdk/v1/metrics", params=params)

    # ── Agent Guardrails ──────────────────────────────────────

    def get_guardrail_config(self, agent_name: str) -> Dict[str, Any]:
        """Get the current guardrail configuration for an SDK agent (read-only). Change it in the NodeLoom app."""
        return self.request("GET", f"/api/sdk/v1/agents/{_segment(agent_name)}/guardrails")

    # ── Remote Control (kill switch) ──────────────────────────────

    def get_agent_control(self, agent_name: str) -> Dict[str, Any]:
        """Fetch the current remote-control payload for an agent.

        Returns ``{halted, halt_reason, halt_source, revision,
        require_guardrails, guardrail_session_ttl_seconds, ...}``.

        When a :class:`ControlRegistry` is configured on this client, the
        registry is updated with the response so subsequent trace operations
        immediately observe the latest state.
        """
        response = self.request("GET", f"/api/sdk/v1/agents/{_segment(agent_name)}/control")
        if self._control_registry is not None and isinstance(response, dict):
            self._control_registry.update_from_payload(response)
        return response

    # ── Key Firewall ──────────────────────────────────────────────

    def list_passes(self, team_id: str) -> List[Dict[str, Any]]:
        """List the passes of a team with their limits and what they spent."""
        return self.request("GET", f"/api/gateway/team/{_segment(team_id)}/passes")

    def stop_pass(
        self, team_id: str, pass_id: str, reason: Optional[str] = None
    ) -> Dict[str, Any]:
        """Stop a pass at once. Answers that are still running are cut off.

        Only a team admin can start it again, in the NodeLoom app.
        """
        return self.request(
            "POST",
            f"/api/gateway/team/{_segment(team_id)}/passes/{_segment(pass_id)}/stop",
            body={"reason": reason} if reason else {},
        )

    def list_requests(
        self,
        team_id: str,
        pass_id: Optional[str] = None,
        outcome: Optional[str] = None,
        page: int = 0,
        size: int = 50,
    ) -> Dict[str, Any]:
        """List calls made with passes, newest first, in ``items``.

        ``outcome`` is one of ALLOWED, BLOCKED, WAITING, FAILED or CUT_OFF.
        """
        params: Dict[str, Any] = {"page": page, "size": size}
        if pass_id:
            params["passId"] = pass_id
        if outcome:
            params["outcome"] = outcome
        return self.request(
            "GET", f"/api/gateway/team/{_segment(team_id)}/requests", params=params
        )

    def close(self) -> None:
        """Close the underlying HTTP session."""
        self._session.close()


class ApiError(Exception):
    """Raised when an API request returns a non-2xx status code."""

    def __init__(self, status_code: int, message: str, response: Optional[Dict[str, Any]] = None):
        self.status_code = status_code
        self.message = message
        self.response = response
        super().__init__(f"API error {status_code}: {message}")
