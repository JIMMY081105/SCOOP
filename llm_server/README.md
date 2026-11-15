# Local text language service

I expose the existing SCOOP structured parser as a small text-only HTTP service.
This optional service is separate from carry-path planning.

```sh
sh llm_server/run_llm_server.sh --backend codex
sh llm_server/run_llm_server.sh --backend replay --replay-cache responses.json
```

```powershell
./llm_server/run_llm_server.ps1 --backend codex
./llm_server/run_llm_server.ps1 --backend replay --replay-cache responses.json
```

`PYTHON` selects the interpreter. The default is `127.0.0.1:8774`.
The runtime uses standard-library HTTP and the dependencies SCOOP already has.
The codex backend uses `CodexClient` directly, with its existing prompt, retry
and cache behavior. `--model` selects the actual Codex model and the model ID
advertised by `/v1/models`. Omitting it preserves the existing backend selection:
`SCOOP_CODEX_MODEL`, or its original default. Replay may use `--model` as its
served identifier. Creating the server does not invoke a model.

`GET /health` reports readiness and counts. `GET /v1/models` lists the one served
model. `POST /v1/chat/completions` accepts the SCOOP schema system message and
the unchanged original user prompt. I unpack them before calling the backend,
so `request_key(prompt, schema)` stays identical to direct or cached use.
The shared `scoop.language.protocol` module builds this text envelope.
There is no `response_format` request field.

Replay requires an explicit file shaped as
`{"responses": {"<original request hash>": {"answer": "fields"}}}`.
The answer object must satisfy the request's schema. A missing file or cache miss
fails explicitly; replay never invokes a model or switches backend.

Only one completion, text messages, and nonstreaming requests are supported.
Images, tools and other modalities fail with HTTP 400. `max_tokens` is accepted
as a compatibility hint; the unchanged Codex adapter does not implement that
per-request token limit. I do not invent token-usage counts in the response.

Set `SCOOP_LM_API_KEY` in the process environment, or supply `--api-key`, to require
a key. It stays in memory. Missing or wrong keys return HTTP 401. Prompts,
headers, backend exceptions, and CLI streams are not written to service logs.
Only the startup address and backend name are printed.

Each completion contains `scoop_metadata`: backend-call counts, completed
requests, elapsed time from `perf_counter`, the exact request hash, and
`exec_invocations_delta` / `total_exec_invocations`. The unit is **codex exec
invocations**. Version checks are excluded. Retries within the CLI are not
visible. A cached/replay answer has zero exec invocations. Failed backend calls
still contribute any exec invocations they actually started.
