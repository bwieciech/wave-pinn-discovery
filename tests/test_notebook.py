import unittest
from pathlib import Path

import nbformat


class TestNotebook(unittest.TestCase):
    def test_notebook_imports_the_project_package_and_has_valid_code(self) -> None:
        # given
        path = Path(__file__).resolve().parents[1] / "wave_discovery.ipynb"
        notebook = nbformat.read(path, as_version=4)

        # when
        nbformat.validate(notebook)
        cells = [cell for cell in notebook.cells if cell.cell_type == "code"]

        # then
        self.assertIn("from wavepinn.", cells[0].source)
        for cell in cells:
            self.assertNotIn("module", cell.metadata)
            compile(cell.source, path.name, "exec")
