import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from mcp_bench.cli import main
from mcp_bench.core import PromptRunResult


class TestCli(unittest.TestCase):
    def test_cli_writes_output_file(self):
        fake_result = PromptRunResult(
            prompt="p",
            model="m",
            temperature=0.0,
            final_response="done",
            chat_history=[{"role": "user", "content": "p"}],
            tool_calls=[],
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / "result.json"
            with mock.patch("mcp_bench.cli.load_mcp_config") as load_cfg, mock.patch(
                "mcp_bench.cli.MCPBenchRunner"
            ) as runner_cls:
                load_cfg.return_value = object()
                runner = runner_cls.return_value
                runner.run_experiment.return_value = [fake_result]

                code = main(
                    [
                        "--config",
                        "config.json",
                        "--model",
                        "model",
                        "--prompt",
                        "hello",
                        "--output",
                        str(output_path),
                    ]
                )

            self.assertEqual(code, 0)
            payload = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(payload[0]["final_response"], "done")


if __name__ == "__main__":
    unittest.main()
