import json
import tempfile
import unittest
from pathlib import Path

from mcp_bench.core import MCPBenchRunner, load_mcp_config


class _Obj:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class _FakeCompletions:
    def __init__(self, responses):
        self._responses = responses

    def create(self, **_kwargs):
        return self._responses.pop(0)


class _FakeClient:
    def __init__(self, responses):
        self.chat = _Obj(completions=_FakeCompletions(responses))


def _make_response(*, content, tool_calls):
    return _Obj(choices=[_Obj(message=_Obj(content=content, tool_calls=tool_calls))])


class TestCore(unittest.TestCase):
    def test_load_mcp_config_from_file(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            config_path = Path(tmp_dir) / "mcp.json"
            config_path.write_text(
                json.dumps(
                    {
                        "functions": [
                            {
                                "name": "add",
                                "description": "add numbers",
                                "parameters": {"type": "object"},
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            config = load_mcp_config(config_path)
            self.assertEqual(config.tools[0]["function"]["name"], "add")

    def test_runner_collects_tool_calls_and_history(self):
        tool_call = _Obj(
            id="call_1",
            type="function",
            function=_Obj(name="add", arguments='{"a": 1, "b": 2}'),
        )
        first_response = _make_response(content=None, tool_calls=[tool_call])
        second_response = _make_response(content="The result is 3.", tool_calls=[])
        client = _FakeClient([first_response, second_response])

        config = load_mcp_config(
            {
                "functions": [
                    {"name": "add", "description": "add", "parameters": {"type": "object"}},
                ]
            }
        )
        runner = MCPBenchRunner(
            model="local-model",
            config=config,
            openai_client=client,
            tool_implementations={"add": lambda a, b: a + b},
        )

        results = runner.run_prompt("add 1 and 2", repeats=1, temperature=0.0)
        self.assertEqual(len(results), 1)
        run = results[0]
        self.assertEqual(run.final_response, "The result is 3.")
        self.assertEqual(len(run.tool_calls), 1)
        self.assertEqual(run.tool_calls[0].name, "add")
        self.assertEqual(run.tool_calls[0].arguments, {"a": 1, "b": 2})
        self.assertEqual(run.tool_calls[0].result, 3)
        self.assertTrue(any(msg["role"] == "tool" for msg in run.chat_history))

    def test_runner_handles_malformed_tool_arguments_json(self):
        bad_tool_call = _Obj(
            id="call_1",
            type="function",
            function=_Obj(name="add", arguments='{"a": 1,'),
        )
        first_response = _make_response(content=None, tool_calls=[bad_tool_call])
        second_response = _make_response(content="done", tool_calls=[])
        client = _FakeClient([first_response, second_response])

        config = load_mcp_config({"functions": [{"name": "add", "parameters": {"type": "object"}}]})
        runner = MCPBenchRunner(model="local-model", config=config, openai_client=client)

        run = runner.run_prompt("bad args")[0]
        self.assertIn("Invalid JSON tool arguments", run.tool_calls[0].result["error"])
        self.assertEqual(run.final_response, "done")

    def test_runner_stops_at_max_turns(self):
        tool_call = _Obj(id="call_1", type="function", function=_Obj(name="noop", arguments="{}"))
        response = _make_response(content=None, tool_calls=[tool_call])
        client = _FakeClient([response])

        config = load_mcp_config({"functions": [{"name": "noop", "parameters": {"type": "object"}}]})
        runner = MCPBenchRunner(model="local-model", config=config, openai_client=client, max_turns=1)

        run = runner.run_prompt("keep going")[0]
        self.assertEqual(run.final_response, "")
        self.assertEqual(len(run.tool_calls), 1)


if __name__ == "__main__":
    unittest.main()
