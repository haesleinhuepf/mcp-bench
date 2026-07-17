from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional

from .core import MCPBenchRunner, load_mcp_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark MCP tool-calling behavior")
    parser.add_argument("--config", required=True, help="Path to MCP JSON config")
    parser.add_argument("--model", required=True, help="Model name to use through OpenAI API")
    parser.add_argument("--prompt", action="append", required=True, help="Prompt to run (can be repeated)")
    parser.add_argument("--repeats", type=int, default=1, help="How often each prompt is repeated")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature")
    parser.add_argument("--base-url", default="http://localhost:11434/v1", help="OpenAI-compatible base URL")
    parser.add_argument("--api-key", default="ollama", help="OpenAI API key")
    parser.add_argument("--output", help="Optional path to write JSON results")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_mcp_config(args.config)
    runner = MCPBenchRunner(
        model=args.model,
        config=config,
        base_url=args.base_url,
        api_key=args.api_key,
    )
    results = runner.run_experiment(args.prompt, repeats=args.repeats, temperature=args.temperature)
    payload = [result.to_dict() for result in results]
    output = json.dumps(payload, indent=2)
    if args.output:
        Path(args.output).write_text(output, encoding="utf-8")
    else:
        print(output)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
