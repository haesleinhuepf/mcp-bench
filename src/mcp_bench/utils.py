from __future__ import annotations

import json
from dataclasses import asdict
from typing import Iterable

from .core import PromptRunResult


def results_to_dataframe(results: Iterable[PromptRunResult]):
    try:
        import pandas as pd
    except ImportError as exc:  # pragma: no cover
        raise ImportError("pandas is required for results_to_dataframe(). Install mcp-bench[dataframe].") from exc

    rows = []
    for result in results:
        rows.append(
            {
                "prompt": result.prompt,
                "model": result.model,
                "temperature": result.temperature,
                "final_response": result.final_response,
                "tool_call_count": len(result.tool_calls),
                "called_functions": [call.name for call in result.tool_calls],
                "tool_calls_json": json.dumps([asdict(call) for call in result.tool_calls]),
            }
        )
    return pd.DataFrame(rows)
