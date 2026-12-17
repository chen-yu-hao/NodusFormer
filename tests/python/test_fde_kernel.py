"""NumPy-only regression tests for the FDE electric-field kernel."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np


def _load_kernel():
  """Load the pure-NumPy kernel without importing optional PySCF dependencies."""
  source_path = (
      Path(__file__).resolve().parents[2]
      / "python"
      / "nodusformer_fde"
      / "fde_advanced.py"
  )
  tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
  function = next(
      node
      for node in tree.body
      if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
      and node.name == "eval_damped_electric_field_kernel"
  )
  namespace = {"np": np}
  exec(compile(ast.Module(body=[function], type_ignores=[]), str(source_path), "exec"), namespace)
  return namespace[function.name]


def test_nonpositive_damping_uses_undamped_coulomb_field():
  """Zero and negative widths must match the native undamped fallback."""
  kernel = _load_kernel()
  diff = np.array(
      [[2.0, -1.0, 0.5], [0.0, 0.0, 0.0]], dtype=np.float64
  )
  radius = np.maximum(np.linalg.norm(diff, axis=-1), 1e-4)
  expected = diff / radius[:, None] ** 3

  for damping in (0.0, -1.0):
    np.testing.assert_allclose(
        kernel(diff, a_damp=damping), expected, rtol=0.0, atol=1e-15
    )
