"""CPU checks for the shared notebook and runner version policy."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from forget_me import runtime_dependencies as dependencies
from forget_me.colab_tuning import collect_environment_diagnostics

REQUIREMENTS = Path(__file__).resolve().parents[1] / "requirements.txt"
PINS = {
    "torch": "2.16.0",
    "torchvision": "0.29.2",
    "numpy": "2.5.5",
    "scikit-learn": "1.9.1",
    "pillow": "12.3.0",
    "pyyaml": "6.0.5",
}


@pytest.mark.parametrize("suffix", ["", "+cu130", "+cpu"])
def test_build_suffix_keeps_exact_build_and_checks_base(monkeypatch, suffix):
    installed = {
        **PINS,
        "torch": PINS["torch"] + suffix,
        "torchvision": PINS["torchvision"] + suffix,
    }
    monkeypatch.setattr(dependencies.metadata, "version", installed.__getitem__)
    for name in ("torch", "torchvision"):
        monkeypatch.setitem(
            dependencies.sys.modules, name, SimpleNamespace(__version__=installed[name])
        )
    result = dependencies.verify_runtime_dependencies(REQUIREMENTS)
    assert result["pins"] == result["base_versions"] == PINS
    assert result["versions"] == installed
    assert result["mismatches"] == {}


def test_imported_build_when_metadata_omits_suffix(monkeypatch):
    monkeypatch.setattr(dependencies.metadata, "version", PINS.__getitem__)
    monkeypatch.setitem(
        dependencies.sys.modules, "torch", SimpleNamespace(__version__="2.16.0+cu130")
    )
    result = dependencies.verify_runtime_dependencies(REQUIREMENTS)
    assert result["versions"]["torch"] == "2.16.0+cu130"
    assert result["distribution_versions"]["torch"] == "2.16.0"
    assert result["base_versions"]["torch"] == "2.16.0"
    monkeypatch.setitem(
        dependencies.sys.modules, "torch", SimpleNamespace(__version__="2.14.1+cu130")
    )
    with pytest.raises(RuntimeError, match="torch"):
        dependencies.verify_runtime_dependencies(REQUIREMENTS)


@pytest.mark.parametrize(
    "package, installed",
    [
        ("torch", "2.14.1+cu130"),
        ("torchvision", "0.26.0+cu128"),
        ("numpy", "2.4.6"),
        ("scikit-learn", "1.9.0"),
        ("pillow", "12.2.0"),
        ("pyyaml", "6.0.4"),
    ],
)
def test_strict_and_diagnostic_modes_report_same_drift(monkeypatch, package, installed):
    versions = {**PINS, package: installed}
    monkeypatch.setattr(dependencies.metadata, "version", versions.__getitem__)
    report = dependencies.verify_runtime_dependencies(REQUIREMENTS, strict=False)
    assert report["mismatches"] == {
        package: {"installed": installed, "pinned": PINS[package], "base": installed.split("+")[0]}
    }
    with pytest.raises(RuntimeError, match=package):
        dependencies.verify_runtime_dependencies(REQUIREMENTS)


def test_missing_pin_or_distribution_fails_closed(tmp_path, monkeypatch):
    pins = tmp_path / "requirements.txt"
    pins.write_text("torch==2.16.0\n", encoding="utf-8")

    def installed(name):
        if name == "torch":
            raise dependencies.metadata.PackageNotFoundError(name)
        return PINS[name]

    monkeypatch.setattr(dependencies.metadata, "version", installed)
    report = dependencies.verify_runtime_dependencies(pins, strict=False)
    assert report["mismatches"]["torch"]["installed"] is None
    assert report["mismatches"]["numpy"]["pinned"] is None
    with pytest.raises(RuntimeError, match="torch.*numpy"):
        dependencies.verify_runtime_dependencies(pins)


def test_notebook_uses_shared_strict_verifier(monkeypatch):
    monkeypatch.setattr(dependencies.metadata, "version", PINS.__getitem__)
    diagnostics = collect_environment_diagnostics(requirements_path=REQUIREMENTS)
    assert diagnostics["dependency_check"] == dependencies.verify_runtime_dependencies(REQUIREMENTS)
    monkeypatch.setattr(dependencies.metadata, "version", {**PINS, "numpy": "2.4.6"}.__getitem__)
    with pytest.raises(RuntimeError, match="numpy"):
        collect_environment_diagnostics(requirements_path=REQUIREMENTS)


def test_colab_l4_profile_is_strict_and_separate(monkeypatch):
    observed = {
        "torch": "2.14.1+cu130", "torchvision": "0.29.1+cu130",
        "numpy": "2.4.6", "scikit-learn": "1.6.1", "pillow": "13.0.0", "pyyaml": "6.0.5",
    }
    profile = REQUIREMENTS.with_name("requirements-colab-l4.txt")
    monkeypatch.setattr(dependencies.metadata, "version", observed.__getitem__)
    for name in ("torch", "torchvision", "numpy"):
        monkeypatch.setitem(
            dependencies.sys.modules, name, SimpleNamespace(__version__=observed[name])
        )
    assert dependencies.verify_runtime_dependencies(profile)["versions"] == observed
    with pytest.raises(RuntimeError, match="torch"):
        dependencies.verify_runtime_dependencies(REQUIREMENTS)
    observed["numpy"] = "2.5.5"
    monkeypatch.setitem(dependencies.sys.modules, "numpy", SimpleNamespace(__version__="2.5.5"))
    with pytest.raises(RuntimeError, match="numpy"):
        dependencies.verify_runtime_dependencies(profile)
