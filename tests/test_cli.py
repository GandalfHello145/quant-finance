import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

from qf_lab import __version__
from qf_lab.cli import build_parser, main
from qf_lab.config import load_config


class CLITests(unittest.TestCase):
    def test_version_command(self) -> None:
        output = StringIO()
        with redirect_stdout(output):
            status = main(["version"])
        self.assertEqual(status, 0)
        self.assertIn(f"qf-research-lab {__version__}", output.getvalue())

    def test_demo_default_configuration_is_packaged(self) -> None:
        args = build_parser().parse_args(["demo"])
        self.assertTrue(args.config.is_file())
        self.assertEqual(
            load_config(args.config).to_dict(),
            load_config(Path("configs/demo.yaml")).to_dict(),
        )

    def test_dashboard_parser_accepts_artifact_root_and_headless_mode(self) -> None:
        args = build_parser().parse_args(
            ["dashboard", "--artifact-root", "research-runs", "--headless"]
        )
        self.assertEqual(args.artifact_root, Path("research-runs"))
        self.assertTrue(args.headless)

    def test_generate_then_validate(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "prices.csv"
            with redirect_stdout(StringIO()):
                generated = main(
                    [
                        "generate",
                        "--output",
                        str(path),
                        "--symbols",
                        "A",
                        "B",
                        "--periods",
                        "30",
                        "--seed",
                        "7",
                    ]
                )
                validated = main(["validate", str(path)])
        self.assertEqual(generated, 0)
        self.assertEqual(validated, 0)


if __name__ == "__main__":
    unittest.main()
