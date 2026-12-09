# Agent gateway branch evaluation

The reference is PrivAiTe v0.8.2 (`27936d7`). Each load run used Python 3.12.12 on an Apple M1 Pro with 16 GiB of RAM. The timed workload used an empty hard block list. The application used the real English Presidio `light` preset and two concurrent detections. The benchmark created a fresh app and warmed its detectors before timing each configuration.

## Requests reaching the provider

Each simulated agent made five consecutive Responses calls. Every turn resent an expanding history containing the Acme Support README and synthetic ticket tool results from the agent fixture. A synthetic email appeared in both the agent instructions and the tool results. The HTTP transport examined the outgoing body and headers. The reference retained the email in its instructions on all 1,100 requests across two series. The enterprise policy sanitized the instructions and tool output on all 1,100 cached requests. Every request completed with HTTP 200, and zero local authentication or session headers reached the provider. [Workload fixture](https://github.com/crp4222/privaite-bench/tree/099f16a/agent_workflow/fixtures/acme_support)

| Sessions | Run | Configuration | p50 ms | p95 ms | p99 ms | Requests/s | Bodies containing the email |
|---:|---|---|---:|---:|---:|---:|---:|
| 10 | A | 0.8.2, shared cache | 39.9 | 71.3 | 77.9 | 219.25 | 50/50 |
| 10 | A | Enterprise, cache off | 249.5 | 276.8 | 277.5 | 40.51 | 0/50 |
| 10 | A | Enterprise, session cache | 41.1 | 260.0 | 268.6 | 118.60 | 0/50 |
| 10 | B | 0.8.2, shared cache | 177.7 | 214.6 | 249.8 | 52.59 | 50/50 |
| 10 | B | Enterprise, cache off | 922.0 | 1253.9 | 1259.6 | 10.64 | 0/50 |
| 10 | B | Enterprise, session cache | 179.5 | 652.7 | 722.6 | 35.89 | 0/50 |
| 100 | A | 0.8.2, shared cache | 412.0 | 478.0 | 482.3 | 237.53 | 500/500 |
| 100 | A | Enterprise, cache off | 2298.3 | 2865.8 | 2882.4 | 42.82 | 0/500 |
| 100 | A | Enterprise, session cache | 460.1 | 1826.6 | 1917.5 | 133.27 | 0/500 |
| 100 | B | 0.8.2, shared cache | 1796.2 | 1921.9 | 1956.6 | 54.45 | 500/500 |
| 100 | B | Enterprise, cache off | 9538.7 | 12639.4 | 12671.1 | 10.59 | 0/500 |
| 100 | B | Enterprise, session cache | 1848.2 | 5786.0 | 6145.4 | 36.78 | 0/500 |

Each session used a separate tenant key. Cold and warm turns both contribute to the percentiles. The isolated cache must scan the identical initial document and instructions once for every tenant. The reference shares detections across users and does less work on prompts. This accounts for part of the tail-latency difference. At 100 sessions the isolated cache logged 1,800 hits and 700 misses per run. Enabling it multiplied throughput by 3.11 in run A and 3.47 in run B. The second series ran slower for every configuration, including the unchanged v0.8.2 control. The experiment did not isolate the cause of the absolute timing variation. The timings exclude network transit and model generation. At 10 sessions each percentile is calculated from 50 observations, so p99 is the slowest observed request. [Measurements as CSV](artifacts/gateway-load.csv)

In an additional shared-document replay, ten sessions of one tenant sent 50 requests. The session cache recorded 70 misses. With `scope: segments`, the same immutable tool output could be reused across those sessions and misses fell to 62. Concurrent cold requests can still duplicate work. Set `--sessions-per-tenant 10 --shared-tool` to reproduce this workload.

Run the harness from this checkout with the public benchmark checked out alongside it. Set `--profile legacy` and point `PYTHONPATH` to a v0.8.2 checkout to reproduce the reference. Use `--sessions 10` for the smaller scenario.

```bash
PYTHONPATH=. HF_HUB_OFFLINE=1 .venv/bin/python scripts/bench_agent_gateway.py \
  --fixture ../privaite-bench/agent_workflow/fixtures/acme_support \
  --profile enterprise --sessions 100 --turns 5 --cache
```

## Protocols, fidelity and detection

- A loopback HTTP server captures the outgoing bytes from Messages, token counting, Responses and Chat Completions, including the real LiteLLM transport for Chat. The tests inject synthetic values into agent prompts, structured tool inputs and outputs and text parts. Additional cases exercise metadata, tool schemas, signed thinking, nested unknown fields, JSON escapes, declared encoded content, split text, quota exhaustion and cancellation of a streaming client.
- The Claude Code CLI used its actual Read tool to read a synthetic email from a local file and returned the exact address in two turns, both direct and through the enterprise gateway. A deterministic HTTP provider received the address directly and only its alias through the gateway. The CLI ran under a macOS sandbox with outbound access limited to the local test port. Strict sanitization also exposed a false positive. Concatenating two prompt parts ending in `SDK.` and starting with `Read` formed what Presidio classified as a URL. The gateway refused that request. Starting the custom prompt with a paragraph break allowed the task to complete.
- An unmodified request recorded from Codex CLI on a synthetic exact-copy task was replayed offline through the enterprise gateway. Its serialized turn metadata was parsed, the provider received an email alias and the streamed reply restored the original. The final Codex check was a captured-request replay. The installed CLI also attempted to connect to its MCP service during the initial client test.
- A loopback recorder in front of Ollama saw an email alias on all eight Ministral requests across Messages and Responses, JSON and SSE, with restoration enabled and disabled. The exact-copy task returned the original on all four restore-enabled requests and the alias on the other four. An earlier run with Qwen3 0.6B also protected the outbound bytes but often omitted or changed the value in its answer. Model behavior affects agent fidelity even when detection succeeds.
- Controlled syntax fixtures isolate substitution from detector recall. Python and Java retained valid syntax and compiled. A second test used real Presidio with an operator-defined identifier pattern. A two-module Python import and constructor call printed 42 before and after protection. The three uses of the private class received the same alias, and both response echoes restored the source exactly. A variant with dotted attribute access was refused when the merged detection extended past the identifier and the replacement failed the syntax check. The tool-boundary fixtures check complete arguments in JSON and fragmented SSE on both native protocols. A refused stream releases no action event.
- The actual Unix-socket listener returned HTTP 200 from a private directory. Direct mTLS on loopback accepted the ephemeral client certificate and refused the handshake without one. An isolated credential and field policy can reuse cached spans. An identical text sent under a different tenant key produces a cache miss.
- All 1,607 documents in the public text suite completed for each of the three PrivAiTe presets, for a total of 4,821 evaluations. On the README's three held-out corpora (TAB, PIILO and Privy, 627 documents per preset), the local checkout protected **44.82%** of direct identifiers with `light`, **72.67%** with `onnx` and **82.90%** with `minilm`. All three agreed with the rate published at the time, at one decimal place (measured on 2026-11-22; since 0.8.5 `light` is published at 44.7%, and this branch has not been run again on that version). Their respective precision figures were 64.05%, 66.53% and 83.49%. These are macro averages using the public scorer. The benchmark worker imported the local branch from its editable checkout. [Benchmark source](https://github.com/crp4222/privaite-bench)
- A real Transformers token classification pipeline with a seeded miniature BERT model returned the same 475 predicted spans when the within-document batch size changed from one to four. Eight model forwards became two. The shipped MiniLM ONNX model has a fixed batch dimension of one.
- The release check builds the wheel and source archive twice and compares their SHA-256 digests. The Docker publishing workflow requests a BuildKit SBOM and provenance attestation. The local runtime inventory includes 98 resolved Python dependencies for the `code` extra on the test machine. It validates against the CycloneDX 1.6 JSON schema. A targeted PyPI advisory check on 2026-11-22 found no known advisories for the three new pinned Tree-sitter packages. [Runtime SBOM](artifacts/gateway-evaluation.cdx.json)

These results cover the workloads above. Syntax-tree equivalence does not prove program equivalence. The strict path-tool mode currently accepts a single exact path argument, buffers a bounded response before releasing it, and depends on the client filesystem seeing the same roots. Multi-host quotas, distributed sessions, and a general cross-language symbol resolver are outside this implementation.
