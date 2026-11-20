"""Load the exact validated policy sources without importing production agents."""

import importlib
import importlib.util
import sys
from functools import cache
from pathlib import Path

REFERENCE = Path(__file__).parent / "fixtures" / "smart_d_v1" / "reference"


@cache
def validated_module(name: str):
    package_name = "_validated_smart_d_v1"
    if package_name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            package_name, REFERENCE / "__init__.py", submodule_search_locations=[str(REFERENCE)]
        )
        package = importlib.util.module_from_spec(spec)
        sys.modules[package_name] = package
        spec.loader.exec_module(package)
    return importlib.import_module(f"{package_name}.{name}")


def validated_d():
    return validated_module("smart_candidates").ExperimentalSmartAgent("D")
