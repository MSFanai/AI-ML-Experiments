"""Execute every notebook cell using this environment and a fresh kernel."""

import os
import sys

from .config import LOCAL, ROOT


def execute():
    for key in ("IPYTHONDIR", "JUPYTER_CONFIG_DIR", "JUPYTER_DATA_DIR",
                "JUPYTER_RUNTIME_DIR", "TEMP", "TMP"):
        folder = LOCAL / key.lower()
        folder.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(folder)
    os.environ["JUPYTER_PLATFORM_DIRS"] = "1"

    import nbformat
    from jupyter_client import KernelManager
    from nbclient import NotebookClient

    path = ROOT / "notebooks" / "experiment.ipynb"
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    manager = KernelManager(kernel_name="python3")
    manager.kernel_spec.argv = [
        sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"
    ]
    client = NotebookClient(notebook, km=manager, timeout=300, record_timing=False)
    try:
        client.execute(cwd=str(path.parent))
    finally:
        if manager.has_kernel:
            manager.shutdown_kernel(now=True)
    nbformat.validate(notebook)
    code = [cell for cell in notebook.cells if cell.cell_type == "code"]
    if not code or any(cell.execution_count is None for cell in code):
        raise RuntimeError("Incomplete notebook execution")
    print(f"Executed all {len(code)} code cells in memory.")


if __name__ == "__main__":
    execute()
