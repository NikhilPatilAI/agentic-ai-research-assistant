# MCP server

The research assistant is also a [Model Context Protocol](https://modelcontextprotocol.io) server,
so an MCP client such as Claude Desktop can call it as a tool. It is built on the official Python
SDK (`mcp` 2.3.0, where `FastMCP` is now called `MCPServer`). Code: [`mcp_server/server.py`](../mcp_server/server.py).

## Tools

| Tool | What it does | Calls an LLM? |
|---|---|---|
| `search_local_corpus(query, k=5)` | Searches the local knowledge base and returns the top chunks with title, source and score. Uses the same `RETRIEVAL_MODE` and `RERANKER` settings as the API. | No |
| `research(question, include_web_search=True, answer_style="concise")` | Runs the input guardrail, then the full agentic graph (router, tool-calling research, fact check, bounded rewrite loop, synthesis). Returns the answer, citations, route, tool calls, loop count and fact-check verdict. May answer "I don't know". | Yes |

`research` applies the same input guardrail as the HTTP API, so an MCP client cannot skip the
safety check. A blocked request comes back as a tool error.

## Run it

bash:

```bash
source .venv/bin/activate
python -m mcp_server
```

PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m mcp_server
```

The server speaks MCP over stdin and stdout, so running it by hand just waits for a client.

## Connect from Claude Desktop

Add an entry to `claude_desktop_config.json` (Settings, Developer, Edit Config), then restart
Claude Desktop. Use absolute paths. Keys can go in the `env` block or in the repository's `.env`
file, which the server loads on start.

```json
{
  "mcpServers": {
    "research-assistant": {
      "command": "/absolute/path/to/agentic-ai-research-assistant/.venv/bin/python",
      "args": ["-m", "mcp_server"],
      "env": {
        "PYTHONPATH": "/absolute/path/to/agentic-ai-research-assistant",
        "VECTOR_BACKEND": "faiss",
        "FAISS_PERSIST_DIR": "/absolute/path/to/agentic-ai-research-assistant/faiss_db"
      }
    }
  }
}
```

On Windows the command is `C:\\path\\to\\agentic-ai-research-assistant\\.venv\\Scripts\\python.exe`.

## What was verified

* `tests/test_mcp_server.py` connects an MCP client to the server in-process and checks tool
  discovery, structured results, and that `research` runs the guardrail before the pipeline
  (and not at all when the guardrail blocks).
* On 2026-12-02 the stdio entry point was launched as a subprocess from a different working
  directory with only `PYTHONPATH` set, and an MCP client listed both tools.
* Not verified here: a session inside Claude Desktop itself (no desktop app in the build
  environment).
