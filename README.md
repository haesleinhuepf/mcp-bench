# mcp-bench

`mcp-bench` is a pip-installable Python package for benchmarking Model Context Protocol (MCP) tool-calling behavior of LLMs via the OpenAI Python API (for example against local Ollama endpoints).

## Install

```bash
pip install .
```

## CLI

```bash
mcp-bench \
  --config /path/to/mcp-config.json \
  --model llama3.1 \
  --prompt "What is 1+2?" \
  --repeats 5 \
  --temperature 0.2 \
  --output results.json
```

## Python API

```python
from mcp_bench import MCPBenchRunner, load_mcp_config, results_to_dataframe

config = load_mcp_config("mcp-config.json")
runner = MCPBenchRunner(model="llama3.1", config=config)
results = runner.run_prompt("What is 1+2?", repeats=3, temperature=0.0)
df = results_to_dataframe(results)
```