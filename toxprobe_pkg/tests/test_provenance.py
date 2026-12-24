"""Regression tests for scripts/runs/provenance_20261224.py: exact code, command and versions, with no personal paths."""
import json
import pathlib
import re
import sys

RUNS = pathlib.Path(__file__).resolve().parents[2] / "scripts" / "runs"
sys.path.insert(0, str(RUNS))
import provenance_20261224 as PV  # noqa: E402


def test_collect_pins_script_and_helper_code():
    import runguard_20261224  # noqa: F401  (a helper living next to the script must be hashed too)
    pv = PV.collect(RUNS / "audit_repro_20261224_r02.py")
    assert pv["script"] == "audit_repro_20261224_r02.py"
    sha = pv["code_sha256"]
    assert sha["audit_repro_20261224_r02.py"] == PV.sha256_file(RUNS / "audit_repro_20261224_r02.py")
    assert sha["runguard_20261224.py"] == PV.sha256_file(RUNS / "runguard_20261224.py")
    assert all(re.fullmatch(r"[0-9a-f]{64}", h) for h in sha.values())


def test_collect_records_versions_command_and_git():
    pv = PV.collect(RUNS / "gf_analysis.py")
    assert pv["packages"]["numpy"] and pv["python"] and isinstance(pv["command"], list)
    g = pv["git"]
    assert set(g) == {"commit", "dirty", "changed_paths", "tracked_diff_sha256"}
    assert g["commit"] is None or re.fullmatch(r"[0-9a-f]{40}", g["commit"])


def test_no_absolute_paths_or_user_names(monkeypatch):
    monkeypatch.setenv("AUDIT_REPRO_BASE", r"C:\Users\someone\Desktop\data")
    monkeypatch.setenv("AUDIT_REPRO_OUT", "/home/someone/results/run")
    monkeypatch.setenv("AUDIT_REPRO_ONLY_AB", "1")
    text = json.dumps(PV.collect(RUNS / "audit_repro_20261224_r02.py"))
    assert "someone" not in text and "Users" not in text and "/home/" not in text
    env = PV.collect(None)["env"]
    assert env["AUDIT_REPRO_BASE"] == "<path>/data" and env["AUDIT_REPRO_ONLY_AB"] == "1"


def test_collect_survives_missing_git(monkeypatch):
    monkeypatch.setattr(PV, "_git", lambda *a, **k: None)
    pv = PV.collect(RUNS / "gf_analysis.py")
    assert pv["git"]["commit"] is None and pv["git"]["dirty"] is None and pv["code_sha256"]["gf_analysis.py"]


def test_result_writers_record_provenance():
    for name in ("audit_repro_20261224_r02.py", "gf_analysis.py", "detfloor_wells_20261224_r02.py"):
        src = (RUNS / name).read_text(encoding="utf-8")
        assert "provenance" in src and ("collect" in src), name


# ---- credentials must never be captured ----
def test_secret_looking_variables_are_not_recorded(monkeypatch):
    for k in ("GF_API_KEY", "AUDIT_REPRO_TOKEN", "DETFLOOR_PASSWORD", "HF_TOKEN", "GITHUB_TOKEN", "AWS_SECRET_ACCESS_KEY"):
        monkeypatch.setenv(k, "SUPER-SECRET-VALUE-123")
    monkeypatch.setenv("AUDIT_REPRO_BASE", "/data/run")              # an allowlisted variable is still recorded
    pv = PV.collect(RUNS / "audit_repro_20261224_r02.py"); text = json.dumps(pv)
    assert "SUPER-SECRET-VALUE-123" not in text
    assert set(pv["env"]) == {"AUDIT_REPRO_BASE"} or set(pv["env"]) <= PV.ALLOWED_ENV
    for k in ("GF_API_KEY", "AUDIT_REPRO_TOKEN", "DETFLOOR_PASSWORD", "HF_TOKEN"):
        assert k not in pv["env"] and k not in text                   # not even the name


def test_secret_flags_in_the_command_line_are_redacted(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run.py", "--out", "/x/y/results", "--api-key", "SECRET1", "--token=SECRET2", "--boot", "1000"])
    cmd = PV.collect(None)["command"]
    assert "SECRET1" not in json.dumps(cmd) and "SECRET2" not in json.dumps(cmd)
    assert cmd == ["run.py", "--out", "<path>/results", "--api-key", "<redacted>", "--token=<redacted>", "--boot", "1000"]


def test_allowlist_covers_every_variable_the_scripts_read():
    """If a script starts reading a new configuration variable, it must be added to ALLOWED_ENV on purpose (or it will not be recorded)."""
    read = set()
    for f in RUNS.glob("*.py"):
        if f.name == "provenance_20261224.py":
            continue
        read |= set(re.findall(r'environ(?:\.get)?[\(\[]\s*["\']([A-Z0-9_]+)["\']', f.read_text(encoding="utf-8")))
    config = {n for n in read if n.startswith(("AUDIT_REPRO_", "DETFLOOR_", "GSE_", "GF_"))}
    assert config <= PV.ALLOWED_ENV, f"not in the allowlist: {sorted(config - PV.ALLOWED_ENV)}"
    assert not any("KEY" in n or "TOKEN" in n or "SECRET" in n or "PASSW" in n for n in PV.ALLOWED_ENV)


# ---- no local paths in results ----
def test_guard_rejects_local_paths():
    import pytest
    for bad in ('{"p": "C:\\\\Users\\\\someone\\\\data"}', '{"p": "C:/data/x"}', '{"p": "/home/someone/x"}', '{"p": "/Users/someone/x"}', '{"p": "/root/x"}'):
        with pytest.raises(SystemExit, match="local paths"):
            PV.assert_no_local_paths(bad)
    with pytest.raises(SystemExit):
        PV.assert_no_local_paths({"inputs": {"cells": str(pathlib.Path.home() / "x" / "cells.parquet")}})
    PV.assert_no_local_paths({"inputs": {"cells": {"file": "cells.parquet", "bytes": 12}}, "n": 3, "label": "plate1/plate10", "ratio": "a:b"})


def test_input_fingerprint_records_a_file_name_not_a_path():
    src = (RUNS / "audit_repro_20261224_r02.py").read_text(encoding="utf-8")
    assert '"path": str(' not in src and '"file": p.name' in src


def test_committed_new_results_hold_no_local_paths():
    root = pathlib.Path(__file__).resolve().parents[2] / "results"
    for folder in sorted(root.glob("audit-repro-20261224-*")):
        for f in folder.glob("*"):
            if f.suffix in (".json", ".md", ".csv", ".log"):
                PV.assert_no_local_paths(f.read_text(encoding="utf-8"), str(f.name))


def test_every_result_writer_uses_the_guard():
    for name in ("audit_repro_20261224_r02.py", "gf_analysis.py", "detfloor_wells_20261224_r02.py"):
        assert "assert_no_local_paths" in (RUNS / name).read_text(encoding="utf-8"), name


def test_guard_catches_unusual_and_non_user_paths():
    import pytest
    bad = [r"D:\.private\cells.parquet", '"D:\\\\.private\\\\cells.parquet"', "D:/.private/x", "/home/.cache/x", "/mnt/c/data", "/content/drive/MyDrive/x", "/tmp/run",
           "/var/folders/ab/cd", "/Users/a/b", "/root/x", r"\\server\share\x", '"\\\\\\\\server\\\\share\\\\x"']
    for b in bad:
        with pytest.raises(SystemExit, match="local paths"):
            PV.assert_no_local_paths(b)


def test_guard_has_no_false_alarms_on_ordinary_result_text():
    for ok in ("pair: x", "plate1/plate10", "gf_trained@17/raw", "a:b", "n/a", "layer:/x", "Bortezomib | Ixazomib", "CVCL_0023|plate1", "log2 vs same-line DMSO",
               "results/audit-repro-20261224-r02", "x:1/2", "<path>/cells.parquet"):
        PV.assert_no_local_paths(ok)


def test_no_local_paths_anywhere_in_committed_results():
    root = pathlib.Path(__file__).resolve().parents[2] / "results"
    for f in root.rglob("*"):
        if f.suffix in (".json", ".md", ".log", ".txt") and f.stat().st_size < 5_000_000:
            PV.assert_no_local_paths(f.read_text(encoding="utf-8", errors="ignore"), str(f.relative_to(root)))
