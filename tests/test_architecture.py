"""Architectural invariant tests: strict layer boundaries across unrender/."""

import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "unrender"
LAYERS = {
    "core": 0,
    "geometry": 1,
    "structures": 1,
    "placement": 1,
    "look": 1,
    "light": 1,
    "environment": 1,
    "camera": 1,
    "shots": 2,
    "review": 2,
    "pipeline": 2,
}


class TestArchitectureLayers(unittest.TestCase):
    def test_lower_layers_never_import_upper_layers(self):
        violations = []
        for py in sorted(ROOT.rglob("*.py")):
            rel = py.relative_to(ROOT)
            pkg = rel.parts[0]
            if pkg not in LAYERS:
                continue
            tree = ast.parse(py.read_text(), filename=str(py))
            for node in ast.walk(tree):
                mods = []
                if isinstance(node, ast.Import):
                    mods = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    mods = [node.module]
                for mod in mods:
                    if mod.startswith("unrender."):
                        target = mod.split(".")[1]
                        if target in LAYERS and LAYERS[target] > LAYERS[pkg]:
                            violations.append(f"{rel} imports {mod}")
        self.assertEqual(violations, [], f"Layer boundary violations: {violations}")


if __name__ == "__main__":
    unittest.main()
