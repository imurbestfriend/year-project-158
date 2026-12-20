"""Inspect saved EDA outputs without executing the notebook or loading a model."""

import hashlib
import json

from sae_steering.paths import EDA_NOTEBOOK
from sae_steering.tracking import project_root, track


def main() -> None:
    notebook = str(EDA_NOTEBOOK)
    data = (project_root() / notebook).read_bytes()
    config = {"notebook": notebook, "sha256": hashlib.sha256(data).hexdigest()}
    with track("eda-snapshot", config, kind="smoke") as run:
        print(f"Run {run.id}")
        code = [c for c in json.loads(data)["cells"] if c["cell_type"] == "code"]
        executed = sum(c.get("execution_count") is not None for c in code)
        errors = sum(o["output_type"] == "error" for c in code for o in c["outputs"])
        run.log(0, code_cells=len(code), executed=executed, saved_errors=errors)
        print(f"{executed}/{len(code)} cells with execution count, {errors} saved errors")
        if not code or errors or executed != len(code):
            raise ValueError("Check the saved notebook outputs")
        run.conclude("Проверены только сохранённые ячейки EDA. Модель не запускалась.")


if __name__ == "__main__":
    main()
