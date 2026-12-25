"""Run the teaching notebook from scratch using the invoking interpreter."""

import argparse
import asyncio
import os
import sys

import nbformat
from nbclient import NotebookClient

from .fetch import ROOT


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    path = ROOT / "notebooks" / "experiment.ipynb"
    book = nbformat.read(path, as_version=4)
    (ROOT / ".tmp").mkdir(exist_ok=True)
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    os.environ["LOKY_MAX_CPU_COUNT"] = "1"
    os.environ["IPYTHONDIR"] = str(ROOT / ".tmp" / "ipython")
    os.environ["JUPYTER_RUNTIME_DIR"] = str(ROOT / ".tmp" / "runtime")
    client = NotebookClient(book, kernel_name="python3", timeout=120, record_timing=False)
    manager = client.create_kernel_manager()
    manager.kernel_spec.argv = [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"]
    client.km = manager
    client.execute(cwd=str(ROOT))
    book.metadata = {"language_info": {"name": "python"}}
    for cell in book.cells:
        cell.metadata = {}
        for output in cell.get("outputs", []):
            if output.output_type == "error" or output.get("name") == "stderr":
                raise RuntimeError("Unexpected notebook error or warning. Review before publishing.")
    nbformat.validate(book)
    nbformat.write(book, path)
    print(f"Executed and validated {sum(c.cell_type == 'code' for c in book.cells)} code cells.")


if __name__ == "__main__":
    main()
