"""Shared discovery and import helper for the native ``ferminet_cpp`` extension."""

from __future__ import annotations

from importlib import import_module
from importlib.machinery import PathFinder
import os
from pathlib import Path
import sys
from types import ModuleType


def import_ferminet_cpp() -> ModuleType:
  """Imports and returns the compiled ``ferminet_cpp`` pybind11 extension."""
  existing = sys.modules.get("ferminet_cpp")
  if existing is not None:
    return existing

  try:
    return import_module("ferminet_cpp")
  except ModuleNotFoundError as exc:
    if exc.name != "ferminet_cpp":
      raise

    root = Path(__file__).resolve().parents[2]
    candidates: list[Path] = []
    env_dir = os.environ.get("FERMINET_CPP_BUILD_DIR", "").strip()
    if env_dir:
      env_path = Path(env_dir)
      candidates.extend([env_path / "python", env_path])
    for build_name in ("build_cuda", "build", "build_cpu"):
      candidates.append(root / build_name / "python")
    candidates.extend(sorted(root.glob("build_*_verify/python")))

    search_paths = [str(p) for p in candidates if p.is_dir()]
    spec = PathFinder.find_spec("ferminet_cpp", search_paths) if search_paths else None
    if spec is None or spec.origin is None:
      raise ImportError(
          "Could not import NodusFormer C++/CUDA extension 'ferminet_cpp'. "
          "Build the ferminet_cpp_py CMake target for this Python interpreter "
          "and put its <build_dir>/python directory on PYTHONPATH "
          "(or set FERMINET_CPP_BUILD_DIR)."
      ) from exc

    parent = str(Path(spec.origin).parent)
    if parent not in sys.path:
      sys.path.insert(0, parent)
    return import_module("ferminet_cpp")
