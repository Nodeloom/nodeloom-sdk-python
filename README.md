# NodeLoom Python SDK

[NodeLoom](https://nodeloom.io) is a firewall for AI keys. Your apps and agents get a pass instead of the real key, with spending, model and tool limits, and you can shut a pass off at once.

You do not need this SDK to use a pass: any OpenAI or Claude client works (see [Use a pass](#use-a-pass)). The SDK adds three things:

- **Agent activity**: see each agent run, its model calls, tool calls and token usage in NodeLoom
- **Guardrail checks**: check text for prompt injection, personal data and your own rules
- **Remote stop**: an agent you stop in NodeLoom can no longer start new runs

## Features

- Fire-and-forget telemetry that never blocks or crashes your application
- Automatic batching and retry with exponential backoff
- Context manager support for traces and spans
- Built-in integrations for LangChain, CrewAI and Claude Managed Agents
- Thread-safe client (individual traces/spans are single-threaded)
- Bounded in-memory queue prevents unbounded memory growth
- Configurable via constructor arguments

## Requirements

- Python 3.9+

## Installation

```bash
pip install nodeloom-sdk
```

With LangChain integration:

```bash
pip install nodeloom-sdk[langchain]
```

With CrewAI integration:

```bash
pip install nodeloom-sdk[crewai]
```

## Quick Start

```python
from nodeloom import NodeLoom, SpanType

client = NodeLoom(api_key="sdk_your_api_key")

with client.trace("my-agent", input={"query": "What is NodeLoom?"}) as trace:
    with trace.span("llm-call", type=SpanType.LLM) as span:
        span.set_input({"messages": [{"role": "user", "content": "What is NodeLoom?"}]})
        # ... call your LLM ...
        span.set_output({"text": "NodeLoom is a firewall for AI keys."})
        span.set_token_usage(prompt=15, completion=20, model="gpt-5.6-terra")

client.shutdown()
```

## Use a pass

Create a pass in NodeLoom, then change the key and the address in the client you already use. Nothing else changes, and the real key never reaches your app.

```python
from openai import OpenAI
from anthropic import Anthropic

openai = OpenAI(base_url="https://api.nodeloom.io/gw/openai/v1", api_key="nlp_your_pass")
claude = Anthropic(base_url="https://api.nodeloom.io/gw/anthropic", api_key="nlp_your_pass")
```

| Provider | Address |
|----------|---------|
| OpenAI | `https://api.nodeloom.io/gw/openai/v1` |
| Claude | `https://api.nodeloom.io/gw/anthropic` |

If you host NodeLoom yourself, use your own address instead of `https://api.nodeloom.io`. A pass (`nlp_...`) is for model and tool calls. The SDK itself uses an API token (`sdk_...`).

## Traces and Spans

A **trace** represents a single end-to-end agent execution. A **span** represents a unit of work within a trace (an LLM call, tool invocation, retrieval step, etc.).

### Span Types

| Type | Description |
|------|-------------|
| `SpanType.LLM` | Language model call |
| `SpanType.TOOL` | Tool or function invocation |
| `SpanType.RETRIEVAL` | Vector search or data retrieval |
| `SpanType.CHAIN` | Pipeline or chain of steps |
| `SpanType.AGENT` | Sub-agent invocation |
| `SpanType.CUSTOM` | User-defined operation |

### Nested Spans

```python
with client.trace("my-agent") as trace:
    with trace.span("agent-step", type=SpanType.AGENT) as parent:
        with trace.span("llm-call", type=SpanType.LLM, parent_span_id=parent.span_id) as child:
            child.set_output({"response": "..."})
            child.set_token_usage(prompt=10, completion=20, model="gpt-5.6-terra")
```

### Custom Metrics

```python
client.metric("answer_seconds", 1.8, unit="s", tags={"region": "eu"})
```

### Error Handling

Traces and spans used as context managers automatically catch exceptions, mark the span/trace as `ERROR`, and re-raise:

```python
with client.trace("my-agent") as trace:
    with trace.span("risky-call", type=SpanType.TOOL) as span:
        raise ValueError("something went wrong")
        # span is automatically marked as ERROR
    # trace is automatically marked as ERROR
```

You can also set errors manually:

```python
span.set_error("Connection timeout")
trace.end(status=TraceStatus.ERROR, error="Agent failed")
```

## LangChain Integration

```python
from nodeloom import NodeLoom
from nodeloom.integrations.langchain import NodeLoomCallbackHandler

client = NodeLoom(api_key="sdk_your_api_key")
handler = NodeLoomCallbackHandler(client)

# Pass the handler to any LangChain chain, agent, or LLM
result = chain.invoke(input, config={"callbacks": [handler]})

client.shutdown()
```

The callback handler automatically instruments LLM calls, chain runs, tool invocations, and retriever queries with proper parent-child span relationships.

## CrewAI Integration

### Decorator

```python
from nodeloom import NodeLoom
from nodeloom.integrations.crewai import instrument_crew

client = NodeLoom(api_key="sdk_your_api_key")

@instrument_crew(client, agent_name="my-crew", agent_version="1.0.0")
def run_crew():
    crew = Crew(agents=[...], tasks=[...])
    return crew.kickoff()

run_crew()
client.shutdown()
```

### Manual Instrumentation

```python
from nodeloom.integrations.crewai import CrewAIInstrumentation

inst = CrewAIInstrumentation(client)
with inst.trace_crew("my-crew") as ctx:
    with ctx.task("research", agent="researcher") as span:
        result = do_research()
        span.set_output({"result": result})
```

## Guardrail Checks

```python
result = client.api.check_guardrails(
    text=user_input,
    detect_prompt_injection=True,
    redact_pii=True,
    agent_name="my-agent",
)
if not result["passed"]:
    ...  # do not send the text to the model
```

The check runs on the text you send. It does not look at anything you do not pass to it.

## Remote Stop

When someone stops an agent, or the whole team, in NodeLoom, the SDK learns about it with the next batch of activity or within 60 seconds, and raises `AgentHaltedError` when the agent starts a new trace:

```python
from nodeloom import AgentHaltedError

try:
    with client.trace("my-agent") as trace:
        ...
except AgentHaltedError as stopped:
    print("Stopped:", stopped)
```

A program that has just started does not know about an earlier stop until its first batch. Call `client.api.get_agent_control("my-agent")` first if that matters.

This stops agents that use the SDK to start their runs. To cut off model access no matter what the agent does, stop its pass. New calls are refused at once, and answers that are still running are cut off within seconds. The API token needs the Operator role for this:

```python
client.api.stop_pass(team_id, pass_id, reason="Key may have leaked")
```

## API Access

`client.api` reads data from NodeLoom: agent runs, passes, calls, costs, metrics and stored keys (names only, never the key). An API token can read, run guardrail checks, report activity, and stop agents and passes. It cannot change anything else, so an agent that is taken over cannot lift its own limits. Make changes in the NodeLoom app.

## Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `api_key` | *required* | SDK API key (starts with `sdk_`) |
| `endpoint` | `https://api.nodeloom.io` | NodeLoom API base URL |
| `environment` | `production` | Deployment environment label |
| `batch_size` | `100` | Max events per batch |
| `flush_interval` | `5.0` | Seconds between automatic flushes |
| `max_retries` | `3` | Retry attempts for failed requests |
| `queue_max_size` | `10000` | Max queued events before dropping |
| `control_poll_interval` | `60.0` | Seconds between checks for a remote stop, 0 to turn them off |
| `timeout` | `10.0` | HTTP request timeout in seconds |
| `enabled` | `True` | Set to `False` to disable telemetry |

## Running Tests

```bash
pip install -e ".[dev]"
pytest
```

## License

MIT
