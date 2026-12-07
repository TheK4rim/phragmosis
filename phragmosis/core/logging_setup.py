"""Logging to rotating files plus crash reports and a crash-recovery marker."""
from __future__ import annotations

import datetime as _dt
import faulthandler
import logging
import logging.handlers
import os
import platform
import sys
import threading
import traceback
from pathlib import Path

from . import paths

_fault_file = None


def setup_logging(level: int = logging.INFO) -> Path:
    log_file = paths.logs_dir() / "phragmosis.log"
    root = logging.getLogger()
    if any(isinstance(h, logging.handlers.RotatingFileHandler) for h in root.handlers):
        return log_file
    root.setLevel(level)
    fh = logging.handlers.RotatingFileHandler(log_file, maxBytes=5 * 1024 * 1024, backupCount=5, encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s [%(threadName)s] %(message)s"))
    root.addHandler(fh)
    sh = logging.StreamHandler(sys.stderr)
    sh.setLevel(logging.WARNING)
    sh.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
    root.addHandler(sh)
    install_crash_handlers()
    logging.getLogger(__name__).info(
        "phragmosis starting: python %s on %s", platform.python_version(), platform.platform()
    )
    return log_file


def write_crash_report(exc_type, exc, tb, where: str = "main") -> Path:
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    path = paths.logs_dir() / f"crash-{stamp}.txt"
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"phragmosis crash report ({where})\n{_dt.datetime.now().isoformat()}\n")
        f.write(f"python {platform.python_version()} / {platform.platform()}\n\n")
        traceback.print_exception(exc_type, exc, tb, file=f)
    logging.getLogger("crash").error("unhandled exception in %s, report: %s", where, path, exc_info=(exc_type, exc, tb))
    return path


def install_crash_handlers() -> None:
    global _fault_file

    def excepthook(exc_type, exc, tb):
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc, tb)
            return
        write_crash_report(exc_type, exc, tb)

    def thread_hook(args):
        write_crash_report(args.exc_type, args.exc_value, args.exc_traceback, where=f"thread {args.thread.name}")

    sys.excepthook = excepthook
    threading.excepthook = thread_hook
    try:  # hard crashes (segfaults in extensions) end up in this file
        _fault_file = open(paths.logs_dir() / "faulthandler.log", "a", encoding="utf-8")
        faulthandler.enable(_fault_file)
    except Exception:
        pass


class SessionMarker:
    """Detects an unclean shutdown of the previous session and a second running instance."""

    def __init__(self, directory: Path | None = None):
        self.path = (Path(directory) if directory else paths.data_home()) / "session.lock"
        self.previous_crashed = False
        self.other_instance: int | None = None  # pid of another running phragmosis GUI
        self._owned = False

    def __enter__(self):
        if self.path.exists():
            try:
                pid = int(self.path.read_text().strip() or "0")
            except ValueError:
                pid = 0
            if pid and pid != os.getpid() and _is_phragmosis(pid):
                self.other_instance = pid
                return self  # leave the other instance's marker alone
            self.previous_crashed = pid != os.getpid()
        self.path.write_text(str(os.getpid()))
        self._owned = True
        return self

    def __exit__(self, *exc):
        if self._owned:
            self.path.unlink(missing_ok=True)
        return False


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        import psutil

        return psutil.pid_exists(pid)
    except Exception:
        return False


def _is_phragmosis(pid: int) -> bool:
    """A live process whose command line mentions phragmosis (guards against reused PIDs)."""
    if not _pid_alive(pid):
        return False
    try:
        import psutil

        return any("phragmosis" in part for part in psutil.Process(pid).cmdline())
    except Exception:
        return False


def latest_crash_report() -> Path | None:
    reports = sorted(paths.logs_dir().glob("crash-*.txt"))
    return reports[-1] if reports else None
