"""NumPy-only regression tests for the FDE electric-field kernel."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

_PY_ROOT = str(Path(__file__).resolve().parents[2] / "python")
if _PY_ROOT not in sys.path:
  sys.path.insert(0, _PY_ROOT)

from nodusformer_fde import eval_damped_electric_field_kernel


def test_nodusformer_fde_import_is_numpy_only_lazy():
  """Importing nodusformer_fde must not eagerly load pyscf, scipy, or jax."""
  env = dict(os.environ)
  env["PYTHONPATH"] = _PY_ROOT
  env["PYTHONDONTWRITEBYTECODE"] = "1"
  out = subprocess.check_output(
      [
          sys.executable,
          "-c",
          (
              "import sys, nodusformer_fde; "
              "print('pyscf' in sys.modules, 'scipy' in sys.modules, 'jax' in sys.modules)"
          ),
      ],
      env=env,
      text=True,
  ).strip()
  assert out == "False False False", f"Unexpected eager imports: {out}"


def test_nonpositive_damping_uses_undamped_coulomb_field():
  """Zero and negative widths must match the native undamped fallback and 1e-4 floor."""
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
          eval_damped_electric_field_kernel(diff, a_damp=damping, damping_mode=mode),
          expected,
          rtol=1e-14,
          atol=1e-15,
      )


def test_invalid_damping_mode_rejected_for_nonpositive_damping():
  """Invalid damping_mode must raise ValueError even when a_damp <= 0."""
  diff = np.array([[1.0, 0.0, 0.0]], dtype=np.float64)
  for damping in (0.0, -2.5, 2.1):
    with pytest.raises(ValueError, match="Unknown damping_mode"):
      eval_damped_electric_field_kernel(diff, a_damp=damping, damping_mode="invalid_mode")


def test_1d_vector_input_shape_and_values():
  """1D (3,) inputs must preserve shape (3,) for both damped and undamped paths."""
  vec_far = np.array([2.0, -1.0, 0.5], dtype=np.float64)
  vec_subfloor = np.array([1e-6, 0.0, 0.0], dtype=np.float64)

  for vec in (vec_far, vec_subfloor):
    r_safe = max(float(np.linalg.norm(vec)), 1e-4)
    expected_undamped = vec / (r_safe ** 3)
    for damping in (0.0, -0.5):
      out = eval_damped_electric_field_kernel(vec, a_damp=damping)
      assert out.shape == (3,)
      np.testing.assert_allclose(out, expected_undamped, rtol=0.0, atol=1e-15)

    for mode in ("tang_toennies", "thole_exp"):
      out_1d = eval_damped_electric_field_kernel(vec, a_damp=2.1, damping_mode=mode)
      out_2d = eval_damped_electric_field_kernel(vec[None, :], a_damp=2.1, damping_mode=mode)[0]
      assert out_1d.shape == (3,)
      np.testing.assert_allclose(out_1d, out_2d, rtol=0.0, atol=1e-15)
