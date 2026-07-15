"""Run the exact workflow used by the command-line offline demonstration."""

from pathlib import Path

from qf_lab.config import load_config
from qf_lab.pipelines import run_research_pipeline

root = Path(__file__).resolve().parents[1]
run = run_research_pipeline(load_config(root / "configs/demo.yaml"), project_root=root)
print(f"Run ID: {run.run_id}")
print(f"Report: {run.report_path}")
print(run.model_comparison)
