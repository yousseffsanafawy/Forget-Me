"""Shared runtime pin verification. Importing this module requires no GPU libraries."""

import sys
from importlib import metadata
from pathlib import Path

RUNTIME_PACKAGES = ("torch", "torchvision", "numpy", "scikit-learn", "pillow", "pyyaml")


def verify_runtime_dependencies(requirements_path: Path, *, strict: bool = True) -> dict:
    """Compare all six base versions and retain exact installed build strings.

    Use strict=False only for diagnostics. Missing pins and distributions are
    mismatches. Device availability is checked separately by the caller.
    """
    pins = {}
    for raw in Path(requirements_path).read_text(encoding="utf-8").splitlines():
        name, separator, pinned = raw.partition("==")
        name = name.strip().lower()
        if separator and name in RUNTIME_PACKAGES:
            if name in pins:
                raise ValueError(f"Duplicate runtime pin for {name}")
            pins[name] = pinned.partition("#")[0].strip()

    versions = {}
    distribution_versions = {}
    base_versions = {}
    mismatches = {}
    for name in RUNTIME_PACKAGES:
        try:
            installed = metadata.version(name)
        except metadata.PackageNotFoundError:
            installed = None
        distribution_versions[name] = installed
        distribution_base = installed.partition("+")[0] if installed else None
        # Some wheels omit +cpu or +cuNNN from metadata. Inspect already-loaded
        # modules without importing torch or initializing a device here.
        module = sys.modules.get(name)
        imported = getattr(module, "__version__", None)
        if installed and imported and "+" not in installed and distribution_base == pins.get(name):
            installed = str(imported)
        base = installed.partition("+")[0] if installed else None
        versions[name] = installed
        base_versions[name] = base
        if not pins.get(name) or pins[name] != base:
            mismatches[name] = {"pinned": pins.get(name), "installed": installed, "base": base}

    if strict and mismatches:
        details = "; ".join(
            f"{name}: pinned={item['pinned']}, installed={item['installed']}"
            for name, item in mismatches.items()
        )
        raise RuntimeError(f"Unapproved runtime dependency mismatch: {details}")
    return {
        "pins": pins,
        "versions": versions,
        "distribution_versions": distribution_versions,
        "base_versions": base_versions,
        "mismatches": mismatches,
    }
