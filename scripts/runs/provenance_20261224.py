"""Run provenance: the exact code, command, environment and package versions behind a results file. Contains no absolute paths, user names or credentials
(only allowlisted configuration variables are recorded, path-valued ones reduced to their last component; secret-looking command-line values are
redacted; git paths are repo-relative)."""
import hashlib
import json
import re
import importlib.metadata as md
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

PACKAGES = ("numpy", "pandas", "scipy", "scikit-learn", "pyarrow", "torch", "transformers", "safetensors")
# EXACT allowlist of the configuration variables the scripts in scripts/runs actually read (test_provenance.py keeps it in sync). Nothing else is
# recorded, not even the names: a prefix match would also capture an unrelated secret such as AUDIT_REPRO_TOKEN or GF_API_KEY.
ALLOWED_ENV = frozenset({
    "AUDIT_REPRO_ACT", "AUDIT_REPRO_AUDIT", "AUDIT_REPRO_BASE", "AUDIT_REPRO_INCLUDE_INERT", "AUDIT_REPRO_L17_RANDOM", "AUDIT_REPRO_L17_TRAINED",
    "AUDIT_REPRO_LAYER_CHECK_ALL", "AUDIT_REPRO_NPERM", "AUDIT_REPRO_ONLY_AB", "AUDIT_REPRO_OUT", "AUDIT_REPRO_OVERWRITE", "AUDIT_REPRO_RECIPE_RANDOM",
    "AUDIT_REPRO_RECIPE_TRAINED", "AUDIT_REPRO_SAVED", "AUDIT_REPRO_SCORES", "DETFLOOR_SYNTH", "DETFLOOR_TEST_BASE", "GSE_COUNTS", "GSE_OUT"})
SECRET_WORDS = ("key", "token", "secret", "passw", "credential", "auth")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git(args, cwd):
    try:
        r = subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True, timeout=30)
        return r.stdout if r.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def _scrub(v):
    """Reduce a path-looking value to its last component; leave flags and numbers as they are."""
    v = str(v)
    return "<path>/" + Path(v.replace("\\", "/")).name if ("/" in v or "\\" in v or (len(v) > 2 and v[1] == ":")) else v


def redact_argv(argv):
    """Command line with path values reduced to file names and the value of any secret-looking flag replaced (--token abc, --api-key=abc)."""
    out, hide = [], False
    for a in argv:
        a = str(a)
        if hide:
            out.append("<redacted>"); hide = False; continue
        if a.startswith("-") and any(w in a.lower() for w in SECRET_WORDS):
            if "=" in a: out.append(a.split("=", 1)[0] + "=<redacted>")
            else: out.append(a); hide = True
            continue
        out.append(_scrub(a))
    return out


def local_modules(script_dir):
    root = Path(script_dir).resolve(); out = {}
    for m in list(sys.modules.values()):
        f = getattr(m, "__file__", None)
        if f and f.endswith(".py"):
            p = Path(f).resolve()
            if p.parent == root:
                out[p.name] = sha256_file(p)
    return out


def collect(script, extra_files=()):
    """Provenance block for a results.json. `script` is the running script's __file__ (None in a notebook: then only versions/env are recorded)."""
    pv = {"recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "python": platform.python_version(), "platform": platform.platform(),
          "packages": {}, "command": redact_argv(sys.argv),
          "env": {k: _scrub(v) for k, v in sorted(os.environ.items()) if k in ALLOWED_ENV}}
    for p in PACKAGES:
        try: pv["packages"][p] = md.version(p)
        except md.PackageNotFoundError: pv["packages"][p] = None
    if script:
        sp = Path(script).resolve(); pv["script"] = sp.name; files = {sp.name: sha256_file(sp)} | local_modules(sp.parent)
        for f in extra_files:
            files[Path(f).name] = sha256_file(f)
        pv["code_sha256"] = dict(sorted(files.items()))
        commit = _git(["rev-parse", "HEAD"], sp.parent); status = _git(["status", "--porcelain"], sp.parent)
        diff = _git(["diff", "HEAD"], sp.parent)
        pv["git"] = {"commit": commit.strip() if commit else None,
                     "dirty": (bool(status.strip()) if status is not None else None),
                     "changed_paths": ([ln[3:] for ln in status.splitlines()] if status else []),
                     "tracked_diff_sha256": (hashlib.sha256(diff.encode()).hexdigest() if diff else None)}
        pv["note"] = "code_sha256 pins the exact script and helper modules even when the working tree is dirty (git.commit alone would not)."
    return pv


_LOCAL_PATH = re.compile(
    r"(?<![A-Za-z0-9_])[A-Za-z]:(?:\\{1,4}|/)"                      # drive path: C:\..., C:\\... (JSON-escaped), C:/..., also D:\.private
    r"|(?<![\w\\])\\{2,4}[\w.$-]+\\{1,2}[\w.$-]"                     # UNC path: \\server\share (raw or JSON-escaped)
    r"|/(?:home|Users|root|mnt|content|Volumes|tmp)/|/var/folders/"  # POSIX user, mount, Colab and temp roots
)


def assert_no_local_paths(text, what="results"):
    """Refuse to write a results file that contains an absolute local path (drive-letter, /home/, /Users/, /root/) or the current user's home folder."""
    text = text if isinstance(text, str) else json.dumps(text, default=str)
    hits = {m.group(0) for m in _LOCAL_PATH.finditer(text)}
    home = str(Path.home())
    for h in {home, home.replace("\\", "/"), home.replace("\\", "\\\\")}:
        if h and h in text:
            hits.add("<home folder>")
    if hits:
        raise SystemExit(f"{what} contain local paths ({sorted(hits)[:3]}); strip them before writing")
