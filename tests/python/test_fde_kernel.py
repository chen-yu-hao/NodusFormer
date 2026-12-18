"""NumPy-only regression tests for the FDE electric-field kernel."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest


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
  """Zero and negative widths must match the native undamped fallback and 1e-4 floor."""
  kernel = _load_kernel()
  diff = np.array(
      [[2.0, -1.0, 0.5], [1e-6, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64
  )
  radius = np.maximum(np.linalg.norm(diff, axis=-1), 1e-4)
  expected = diff / radius[:, None] ** 3
  # Explicitly verify the non-zero sub-floor point is clamped at r=1e-4 (not 1e-6).
  np.testing.assert_allclose(expected[1], np.array([1e6, 0.0, 0.0]), rtol=1e-14, atol=0.0)

  for mode in ("tang_toennies", "thole_exp"):
    for damping in (0.0, -1.0):
      np.testing.assert_allclose(
          kernel(diff, a_damp=damping, damping_mode=mode),
          expected,
          rtol=1e-14,
          atol=1e-15,
      )


def test_invalid_damping_mode_rejected_for_nonpositive_damping():
  """Invalid damping_mode must raise ValueError even when a_damp <= 0."""
  kernel = _load_kernel()
  diff = np.array([[1.0, 0.0, 0.0]], dtype=np.float64)
  for damping in (0.0, -2.5, 2.1):
    with pytest.raises(ValueError, match="Unknown damping_mode"):
      kernel(diff, a_damp=damping, damping_mode="invalid_mode")


def test_1d_vector_input_shape_and_values():
  """1D (3,) inputs must preserve shape (3,) for both damped and undamped paths."""
  kernel = _load_kernel()
  vec_far = np.array([2.0, -1.0, 0.5], dtype=np.float64)
  vec_subfloor = np.array([1e-6, 0.0, 0.0], dtype=np.float64)

  for vec in (vec_far, vec_subfloor):
    r_safe = max(float(np.linalg.norm(vec)), 1e-4)
    expected_undamped = vec / (r_safe ** 3)
    for damping in (0.0, -0.5):
      out = kernel(vec, a_damp=damping)
      assert out.shape == (3,)
      np.testing.assert_allclose(out, expected_undamped, rtol=0.0, atol=1e-15)

    for mode in ("tang_toennies", "thole_exp"):
      out_1d = kernel(vec, a_damp=2.1, damping_mode=mode)
      out_2d = kernel(vec[None, :], a_damp=2.1, damping_mode=mode)[0]
      assert out_1d.shape == (3,)
      np.testing.assert_allclose(out_1d, out_2d, rtol=0.0, atol=1e-15)
