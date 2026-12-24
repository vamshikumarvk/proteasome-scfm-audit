"""Output-folder guard and run ids. A research run must never write into a folder that already holds results, and two runs started at once must
not share one folder: sensitivity or partial runs share the default design's code path, so without this a sensitivity run silently replaced the
headline output, and two simultaneous runs could both pass a check-then-create test."""
import atexit
import os
import time
from pathlib import Path

LOCK = ".run.lock"


def run_id(base_id: str, include_inert: bool = False, only_ab: bool = False) -> str:
    """Distinct id (and therefore distinct default output folder) for every mode. Sensitivity and partial runs never share the headline id."""
    if include_inert:
        return base_id.replace("-r02", "-r03-ixazomib-included") if base_id.endswith("-r02") else base_id + "-ixazomib-included"
    return base_id + "-partial-ab" if only_ab else base_id


def release_out(out) -> None:
    try: os.remove(Path(out) / LOCK)
    except FileNotFoundError: pass


def prepare_out(out, overwrite: bool = False) -> Path:
    """Claim `out` for ONE run. The claim is an exclusive-create lock file (atomic: of any number of simultaneous callers exactly one wins), taken before
    the emptiness check, so check-then-create cannot interleave. Refuses a folder that already holds results unless overwrite is True. The lock is
    removed at exit; a crashed run leaves it behind, which blocks reuse until it is deleted by hand."""
    out = Path(out)
    if out.exists() and not out.is_dir():
        raise SystemExit(f"{out} exists and is not a folder")
    out.mkdir(parents=True, exist_ok=True)
    lock = out / LOCK
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise SystemExit(f"{out} is claimed by another run (found {LOCK}). If no run is active (a crashed run), delete {LOCK} yourself.")
    with os.fdopen(fd, "w") as fh:
        fh.write(f"pid={os.getpid()} started={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
    if any(p.name != LOCK for p in out.iterdir()) and not overwrite:
        release_out(out)
        raise SystemExit(f"{out} already holds results; refusing to overwrite an existing run. Choose a fresh output folder, or set the overwrite variable on purpose.")
    atexit.register(release_out, out)
    return out


def atomic_write_text(path, text: str) -> None:
    """Write to a temporary file in the same folder, then rename: a reader or a second run never sees a half-written results file."""
    path = Path(path); tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8"); os.replace(tmp, path)
