# Recorded provider streams (oss-0105, M3)

Real streamed answers, recorded 2026-12-18 with `record_streams.py` (the M3 recorder kit) on the owner's laptop, to the
prompt "In two short sentences, what is a semantic cache?". Only the SSE bytes are kept; ids are replaced with
`*-RECORDED`, and every file was checked for the keys used.

| File | Provider and model | Case |
|---|---|---|
| `openai-plain.sse` | OpenAI gpt-4o-mini | a finished answer (`stop`) |
| `openai-cut.sse` | OpenAI gpt-4o-mini | `max_tokens` 5 (`length`) |
| `openai-usage.sse` | OpenAI gpt-4o-mini | `stream_options.include_usage` (a usage chunk with `choices: []`) |
| `openai-tool.sse` | OpenAI gpt-4o-mini | a tool call (`tool_calls`), asked with `tool_choice: required` |
| `anthropic-plain.sse` | Anthropic claude-haiku-4-5 | a finished answer (`end_turn`) |
| `anthropic-cut.sse` | Anthropic claude-haiku-4-5 | `max_tokens` 5 |
| `gemini-plain.sse` | Gemini gemini-3.5-flash-lite (OpenAI-compatible) | a finished answer |
| `gemini-cut.sse` | Gemini gemini-3.5-flash-lite (OpenAI-compatible) | `max_tokens` 5 |

`sulci/proxy/streams.py` is tested against these bytes, so the event shapes are the providers', not from memory.
