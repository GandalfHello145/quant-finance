"""Execute this project's plain-Python notebooks and store text outputs.

This small verification runner supports the notebook cells shipped here,
which use Python and stdout. For arbitrary rich output or IPython magics use
Jupyter/nbclient instead. Run only notebooks whose Python code you trust.
"""

import contextlib
import io
import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    for path in sorted((root / "notebooks").glob("*.ipynb")):
        notebook = json.loads(path.read_text())
        namespace = {"__name__": "__main__"}
        count = 0
        for cell in notebook["cells"]:
            if cell["cell_type"] != "code":
                continue
            count += 1
            stream = io.StringIO()
            with contextlib.redirect_stdout(stream):
                exec(compile("".join(cell["source"]), str(path), "exec"), namespace)
            cell["execution_count"] = count
            cell["outputs"] = [{"output_type": "stream", "name": "stdout",
                                "text": stream.getvalue().splitlines(True)}]
        path.write_text(json.dumps(notebook, indent=1) + "\n")
        print(f"Executed {path.name}: {count} code cells")


if __name__ == "__main__":
    main()

