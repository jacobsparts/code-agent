# Configuration

## `~/.code-agent/config.py`

Code Agent loads `~/.code-agent/config.py` on startup, if it exists. This is the main
configuration file: use it to set API keys and default models, or to register custom
providers and models—any OpenAI-compatible endpoint, a local Ollama instance, a corporate
proxy, a custom API wrapper, etc.

API keys can be set through `<PROVIDER>_API_KEY` environment variables here. Code Agent
also loads environment variables from a project `.env` file, and `.env.example` lists the
standard names.

Provider definitions accept `api_key` directly. This is useful for endpoints such as Codex
or Cursor gateways, local servers, and corporate proxies. If `api_key` is omitted, a
provider falls back to its `<PROVIDER>_API_KEY` environment variable.

The following functions are injected into the config's namespace before it runs:

| Name | Description |
|------|-------------|
| `register_provider(name, **kwargs)` | Register a new API provider |
| `register_model(provider, alias, **kwargs)` | Register a model under a provider |
| `registry` | The `EndpointRegistry` instance (for advanced use) |

### `register_provider` parameters

| Parameter | Description |
|-----------|-------------|
| `host` | API hostname (e.g. `"api.openai.com"`) |
| `path` | Default request path (e.g. `"/v1/chat/completions"`) |
| `api_key` | API key for the provider; defaults to `<PROVIDER>_API_KEY` from the environment |
| `port` | Port, default `443` |
| `api_type` | `"completions"` (OpenAI-compatible Chat Completions, default), `"responses"` (OpenAI-compatible Responses), `"messages"` (Anthropic), or `"gemini"` (Google) |
| `models_path` | Optional model listing path, such as `"/v1/models"`; enables lazy model discovery |
| `model_defaults` | Default arguments for both explicitly registered and discovered models |
| `preserve_reasoning` | Replay previously captured reasoning where supported (default `False`) |
| `timeout` | Request timeout in seconds |
| `rpm` | Host-wide requests-per-minute limit |
| `concurrency` | Strict host-wide active-request limit; enables admission when configured |
| `headers` | Extra HTTP headers for Chat Completions requests and model discovery |

### `register_model` parameters

| Parameter | Description |
|-----------|-------------|
| `provider` | Provider name (must match a registered provider) |
| `alias` | Name within the provider; select it as `provider/alias` |
| `aliases` | Optional standalone names for selecting the model (string or list) |
| `model` | Actual model identifier sent to the API (defaults to `alias`) |
| `path` | Override the provider's default path for this model |
| `context_window` | Context window size in tokens |
| `max_input_tokens` | Maximum input size in tokens |
| `context_constraint` | Code Agent's target for managing conversation size |
| `effort` | Default reasoning effort for OpenAI-compatible requests |
| `tool_mode` | `None` for direct Python, or `"repl_execute"` to send Python through a native tool call on Responses and Chat Completions |
| `preserve_reasoning` | Override the provider's reasoning replay setting |
| `input_cost` | Cost per million input tokens (USD) |
| `output_cost` | Cost per million output tokens (USD) |
| `cached_cost` | Cost per million cached input tokens (USD) |
| `reasoning_cost` | Cost per million reasoning tokens (USD) |
| `config` | Extra body parameters merged into every request (e.g. `{"temperature": 0.7}`) |
| `timeout` | Per-model timeout override |
| `headers` | Extra HTTP headers; merged over the provider headers |

### Model discovery

Add `models_path="/v1/models"` to a provider's `register_provider(...)` call to
opt in. Use the provider's actual listing path; `path` still controls inference.
Discovery sends an HTTPS `GET` to that path using the provider's host, port,
and API key. To disable discovery, omit `models_path` or set it to `None`, then
restart `coda`. Explicit model registrations still work.

Code Agent queries each opted-in provider at most once per process, including
failed attempts. Opening `/model` queries any remaining opted-in providers. An
unknown qualified name such as `gateway/my-model` queries only that provider,
including during startup validation. Known models and unknown bare names don't
trigger discovery.

The endpoint must return an object with a `data` array of models:

```json
{
  "data": [
    {"id": "my-model", "limit": {"context": 200000, "input": 160000}},
    {"id": "another-model"}
  ]
}
```

Discovery reads `limit.context`, `context_length`, or `context_window` (in that
order) for the context window, and `limit.input` for the input limit. Token
limits must be positive integers. Valid reported limits override
`model_defaults` for discovered models; discovery doesn't overwrite explicit
registrations. `context_constraint` is configured locally, not discovered.

Explicit model arguments override `model_defaults`; `config` and `headers`
merge by key. `model_defaults` works even with discovery disabled.

### Examples

**API keys and default model cycle:**

```python
import os

os.environ["ANTHROPIC_API_KEY"] = "sk-ant-..."
os.environ["OPENAI_API_KEY"] = "sk-..."

code_agent_model = [
    "anthropic/claude-sonnet-4-6",
    "openai/gpt-5.4",
]
```

The first entry is used at startup. At an empty prompt, use `Tab` and `Shift+Tab` to cycle
through the list.

**Local Ollama:**

```python
register_provider("ollama",
    host="localhost",
    port=11434,
    path="/v1/chat/completions",
    api_key="ollama",  # Placeholder for a local server that does not require authentication
    api_type="completions",
    timeout=300,
)
register_model("ollama", "my-coder",
    model="my-coder-model:latest",
    context_window=32768,
)
```

**Corporate OpenAI proxy:**

```python
register_provider("corp",
    host="my-company-proxy.internal",
    path="/openai/v1/chat/completions",
    api_type="completions",
    timeout=120,
    headers={"X-Proxy-Token": "..."},
)
register_model("corp", "fast",
    model="your-model-name",
    headers={"X-Route": "fast"},
    input_cost=5.0,
    output_cost=15.0,
)
```

For Chat Completions, model headers override provider headers with the same
name. Discovery uses only provider headers. Other inference transports do not
send these custom headers.

Responses requests default to streaming. Set `config={"stream": False}` on a
model or in `model_defaults` to request a non-streaming response.

**Set environment variables:**

```python
import os
os.environ["OPENAI_API_KEY"] = "sk-..."
```

The config file is plain Python executed at startup, so you can set environment
variables, read from secrets managers, or do anything else you need.

### Selecting a model

Once registered, select any model with:

```bash
coda --model ollama/my-coder
```

Open `/model` to pick a model, or use `/model provider/model` to select one
directly. In the picker, press **T** to switch between direct Python and
`repl_execute` on Responses and Chat Completions routes, or **R** to toggle
reasoning replay. **Enter** applies the highlighted selection; **Esc** cancels.
Confirmed settings are saved per resolved model in
`~/.code-agent/model_options.json`. API type determines whether **T** is
available; it doesn't prove that an individual model supports native tool calls.

The **R** toggle only controls replay. It neither requests reasoning from the
provider nor deletes captured reasoning. Turning it back on can replay
compatible reasoning blocks still in active history.

### Setting reasoning effort

Use `/effort` to show the current value or `/effort medium` to change it. Values
are single words; accepted values depend on the provider. `null` omits the
effort parameter, `none` sends the literal value, and `default` clears the saved
choice and restores the configured default. Interactive choices are saved per
resolved model in `~/.code-agent/efforts.json`.

Use a bracketed effort with `code_agent_model`, `--model`, or `/model <name>`:

```python
code_agent_model = "openai/gpt-5.6-sol [medium]"
```

Quote the whole value on the command line, for example
`coda --model 'openai/gpt-5.6-sol [medium]'`. Startup values override saved
choices for that launch without replacing them. A bracketed `/model` selection
saves the effort, just like `/effort`. For older built-in names such as
`openai/gpt-5.6-sol-medium`, use `openai/gpt-5.6-sol [medium]` instead.

For a deeper understanding of how providers and models are resolved, see [`code_agent/llm_registry.py`](../code_agent/llm_registry.py).
