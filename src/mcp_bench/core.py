from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Union

try:
    from openai import OpenAI

    _OPENAI_AVAILABLE = True
except ImportError:  # pragma: no cover
    OpenAI = Any  # type: ignore[misc,assignment]
    _OPENAI_AVAILABLE = False


JsonDict = Dict[str, Any]


@dataclass
class ToolCallRecord:
    name: str
    arguments: JsonDict
    result: Any


@dataclass
class PromptRunResult:
    prompt: str
    model: str
    temperature: float
    final_response: str
    chat_history: List[JsonDict] = field(default_factory=list)
    tool_calls: List[ToolCallRecord] = field(default_factory=list)

    def to_dict(self) -> JsonDict:
        data = asdict(self)
        data["tool_calls"] = [asdict(call) for call in self.tool_calls]
        return data


@dataclass
class MCPConfig:
    raw: JsonDict
    tools: List[JsonDict]

    def to_openai_tools(self) -> List[JsonDict]:
        return self.tools


def _normalize_tools(raw_config: JsonDict) -> List[JsonDict]:
    if isinstance(raw_config.get("tools"), list):
        tools = raw_config["tools"]
        normalized = []
        for tool in tools:
            if isinstance(tool, dict) and tool.get("type") == "function" and "function" in tool:
                normalized.append(tool)
            elif isinstance(tool, dict) and "name" in tool:
                normalized.append({"type": "function", "function": tool})
        return normalized
    if isinstance(raw_config.get("functions"), list):
        return [{"type": "function", "function": fn} for fn in raw_config["functions"] if isinstance(fn, dict)]
    return []


def load_mcp_config(config: Union[str, Path, JsonDict]) -> MCPConfig:
    if isinstance(config, (str, Path)):
        raw = json.loads(Path(config).read_text(encoding="utf-8"))
    else:
        raw = config
    return MCPConfig(raw=raw, tools=_normalize_tools(raw))


class MCPBenchRunner:
    def __init__(
        self,
        model: str,
        config: MCPConfig,
        *,
        openai_client: Optional[OpenAI] = None,
        base_url: str = "http://localhost:11434/v1",
        api_key: str = "ollama",
        tool_implementations: Optional[Dict[str, Callable[..., Any]]] = None,
        max_turns: int = 8,
    ) -> None:
        self.model = model
        self.config = config
        if openai_client is not None:
            self.client = openai_client
        else:
            if not _OPENAI_AVAILABLE:
                raise ImportError("openai is required to create a default client. Install mcp-bench dependencies.")
            self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.tool_implementations = tool_implementations or {}
        self.max_turns = max_turns

    def _tool_by_name(self, name: str) -> Optional[JsonDict]:
        for item in self.config.tools:
            function = item.get("function", {})
            if function.get("name") == name:
                return function
        return None

    def _execute_tool(self, name: str, arguments: JsonDict) -> Any:
        if name in self.tool_implementations:
            return self.tool_implementations[name](**arguments)
        function_spec = self._tool_by_name(name) or {}
        if "result" in function_spec:
            return function_spec["result"]
        if "mock_result" in function_spec:
            return function_spec["mock_result"]
        return {"error": f"No implementation registered for tool '{name}'."}

    def _assistant_message_to_dict(self, message: Any) -> JsonDict:
        tool_calls = []
        for call in getattr(message, "tool_calls", []) or []:
            tool_calls.append(
                {
                    "id": getattr(call, "id", None),
                    "type": getattr(call, "type", "function"),
                    "function": {
                        "name": getattr(call.function, "name", ""),
                        "arguments": getattr(call.function, "arguments", "{}"),
                    },
                }
            )
        payload = {"role": "assistant", "content": getattr(message, "content", None)}
        if tool_calls:
            payload["tool_calls"] = tool_calls
        return payload

    @staticmethod
    def _safe_json_dumps(value: Any) -> str:
        try:
            return json.dumps(value)
        except (TypeError, ValueError):
            return json.dumps({"non_serializable_result": repr(value)})

    def run_prompt(self, prompt: str, *, repeats: int = 1, temperature: float = 0.0) -> List[PromptRunResult]:
        results: List[PromptRunResult] = []
        for _ in range(repeats):
            messages: List[JsonDict] = [{"role": "user", "content": prompt}]
            history: List[JsonDict] = [{"role": "user", "content": prompt}]
            tool_records: List[ToolCallRecord] = []
            final_response = ""

            for _ in range(self.max_turns):
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    tools=self.config.to_openai_tools(),
                    tool_choice="auto",
                    temperature=temperature,
                )
                message = response.choices[0].message
                assistant_message = self._assistant_message_to_dict(message)
                messages.append(assistant_message)
                history.append(assistant_message)

                tool_calls = assistant_message.get("tool_calls") or []
                if not tool_calls:
                    final_response = assistant_message.get("content") or ""
                    break

                for call in tool_calls:
                    name = call["function"]["name"]
                    raw_args = call["function"].get("arguments") or "{}"
                    try:
                        args = json.loads(raw_args)
                    except json.JSONDecodeError as exc:
                        args = {"_raw_arguments": raw_args}
                        tool_result = {"error": f"Invalid JSON tool arguments for '{name}': {exc.msg}"}
                    else:
                        tool_result = self._execute_tool(name, args)
                    tool_records.append(ToolCallRecord(name=name, arguments=args, result=tool_result))
                    tool_message = {
                        "role": "tool",
                        "tool_call_id": call.get("id"),
                        "name": name,
                        "content": self._safe_json_dumps(tool_result),
                    }
                    messages.append(tool_message)
                    history.append(tool_message)

            results.append(
                PromptRunResult(
                    prompt=prompt,
                    model=self.model,
                    temperature=temperature,
                    final_response=final_response,
                    chat_history=history,
                    tool_calls=tool_records,
                )
            )
        return results

    def run_experiment(
        self,
        prompts: Iterable[str],
        *,
        repeats: int = 1,
        temperature: float = 0.0,
    ) -> List[PromptRunResult]:
        all_results: List[PromptRunResult] = []
        for prompt in prompts:
            all_results.extend(self.run_prompt(prompt, repeats=repeats, temperature=temperature))
        return all_results
