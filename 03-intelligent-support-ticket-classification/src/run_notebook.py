"""Execute the walkthrough locally without writing kernel metadata to Git."""

import os
import sys

from .config import ROOT


def execute():
    local = ROOT / ".local"
    for key in ("IPYTHONDIR", "JUPYTER_CONFIG_DIR", "JUPYTER_DATA_DIR",
                "JUPYTER_RUNTIME_DIR", "MPLCONFIGDIR", "TEMP", "TMP"):
        folder = local / key.lower()
        folder.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(folder)
    os.environ["JUPYTER_PLATFORM_DIRS"] = "1"

    import nbformat
    from nbclient import NotebookClient
    from jupyter_client import KernelManager

    path = ROOT / "notebooks" / "experiment.ipynb"
    book = nbformat.read(path, as_version=4)
    nbformat.validate(book)
    kernel = KernelManager(kernel_name="python3")
    kernel.kernel_spec.argv = [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"]
    client = NotebookClient(book, timeout=300, km=kernel, record_timing=False)
    try:
        client.execute(cwd=str(path.parent))
    finally:
        if kernel.has_kernel:
            kernel.shutdown_kernel(now=True)
    code = [cell for cell in book.cells if cell.cell_type == "code"]
    if not all(cell.execution_count is not None for cell in code):
        raise RuntimeError("Notebook execution incomplete")
    nbformat.validate(book)
    print(f"Executed {len(code)} code cells. Outputs kept in memory only.")


if __name__ == "__main__":
    execute()
