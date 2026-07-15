"""Research artifact serialization, plots, and Markdown reporting."""

from qf_lab.reporting.plots import create_research_figures
from qf_lab.reporting.report import render_research_report
from qf_lab.reporting.serialization import json_ready, write_json

__all__ = [
    "create_research_figures",
    "json_ready",
    "render_research_report",
    "write_json",
]
