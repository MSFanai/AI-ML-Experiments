"""Execute the notebook in a fresh kernel, keeping only successful runs."""

import asyncio
import sys

import nbformat
from nbclient import NotebookClient

from .config import ROOT


def main():
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    path = ROOT / "notebooks/experiment.ipynb"
    notebook = nbformat.read(path, as_version=4)
    client = NotebookClient(
        notebook, timeout=300, kernel_name="python3", record_timing=False
    )
    client.execute(cwd=str(path.parent), transport_encryption="required")
    nbformat.validate(notebook)
    nbformat.write(notebook, path)
    print(f"Executed {sum(c.cell_type == 'code' for c in notebook.cells)} code cells.")


if __name__ == "__main__":
    main()
