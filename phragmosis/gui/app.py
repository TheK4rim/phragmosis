"""Application start-up: logging, crash recovery, database checks and backups, then the main window.

Nothing here starts training: sessions start only from the confirmed TRAIN
workflow on the Training page (or the command-line tool with its own
confirmation).
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from typing import Optional

log = logging.getLogger("phragmosis.app")


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="phragmosis", description="phragmosis chess engine — desktop application")
    ap.add_argument("--home", help="data folder (default: per-user data directory; or set PHRAGMOSIS_HOME)")
    ap.add_argument("--engine", help="path of the phragmosis engine binary (overrides the saved setting once)")
    ap.add_argument("--page", help="page to open first (dashboard, play, analysis, chesscom, training, ...)")
    ap.add_argument("--smoke-test", action="store_true",
                    help="open every page once, close cleanly and exit (used by CI with QT_QPA_PLATFORM=offscreen)")
    ap.add_argument("--version", action="store_true", help="print the version and exit")
    return ap.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    from .. import __version__

    if args.version:
        print(f"phragmosis {__version__}")
        return 0
    if args.home:
        os.environ["PHRAGMOSIS_HOME"] = os.path.abspath(args.home)

    from ..core import paths
    from ..core.backup import apply_pending_restore
    from ..core.logging_setup import SessionMarker, latest_crash_report, setup_logging

    setup_logging()
    restored_from = apply_pending_restore()

    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication, QMessageBox

    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("phragmosis")
    app.setApplicationVersion(__version__)
    app.setOrganizationName("phragmosis")

    from . import resources, theme

    app.setWindowIcon(resources.app_icon())
    theme.apply(app, "dark")

    with SessionMarker() as marker:
        if marker.other_instance:
            QMessageBox.information(None, "phragmosis", f"phragmosis is already running (process {marker.other_instance}). "
                                    "Only one window can use the same data folder at a time.")
            return 1
        try:
            db = open_database(QMessageBox)
        except Exception as e:  # newer schema, unreadable file ...
            log.exception("database could not be opened")
            QMessageBox.critical(None, "phragmosis", f"The database could not be opened:\n{e}\n\n"
                                 f"Data folder: {paths.data_home()}")
            return 2
        if db is None:
            return 2

        from ..training.orchestrator import recover_interrupted_runs

        interrupted = recover_interrupted_runs(db)
        try:
            age = db.last_backup_age_hours()
            if age is None or age > 24:
                db.backup()
        except Exception:
            log.exception("daily backup failed")

        from .context import AppContext
        from .main_window import MainWindow

        ctx = AppContext(db)
        if args.engine:
            ctx.settings.engine_path = os.path.abspath(args.engine)
        theme.apply(app, ctx.settings.theme)
        win = MainWindow(ctx)
        win.show()
        if args.page:
            win.go(args.page)

        notes = []
        if restored_from is not None:
            notes.append(f"The database was restored from a backup. The previous database was kept as {restored_from}.")
        if interrupted:
            notes.append("Training session(s) " + ", ".join(f"#{i}" for i in interrupted) + " ended without shutting "
                         "down (for example a crash or power loss) and are marked as interrupted. Nothing from them "
                         "was promoted; finished checkpoints remain in their run folders.")
        if marker.previous_crashed:
            report = latest_crash_report()
            notes.append("phragmosis did not shut down cleanly last time."
                         + (f" The last crash report is {report}." if report else ""))

        if args.smoke_test:
            QTimer.singleShot(0, lambda: smoke_test(win))
        else:
            def after_start():
                for n in notes:
                    QMessageBox.information(win, "phragmosis", n)
                if marker.previous_crashed:
                    win.offer_restore()
                else:
                    win.clear_autosave()

            QTimer.singleShot(200, after_start)
        rc = app.exec()
        db.close()
        log.info("phragmosis exited with code %d", rc)
        return rc


def open_database(QMessageBox):
    """Opens the database and checks its integrity; offers the newest backup if the check fails."""
    from ..core import paths
    from ..core.backup import apply_pending_restore, schedule_restore
    from ..core.db import Database

    db = Database()
    if db.integrity_ok():
        return db
    log.error("database integrity check failed: %s", db.path)
    backups = sorted(paths.backups_dir().glob("phragmosis-*.db"))
    if not backups:
        QMessageBox.critical(None, "phragmosis", f"The database {db.path} is damaged and there is no backup. "
                             "Move the file away to start with a new database.")
        db.close()
        return None
    r = QMessageBox.question(None, "phragmosis", f"The database is damaged. Restore the newest backup ({backups[-1].name})?"
                             " The damaged database is kept next to it.", QMessageBox.Yes | QMessageBox.No,
                             QMessageBox.Yes)
    if r != QMessageBox.Yes:
        return db  # the user chose to continue with the damaged file
    db.close()
    schedule_restore(backups[-1])
    apply_pending_restore()
    return Database()


def smoke_test(win) -> None:
    """Visits each page, then closes the window (exercising the normal shutdown path)."""
    from PySide6.QtWidgets import QApplication

    for key in win.keys:
        win.go(key)
        QApplication.processEvents()
    log.info("smoke test visited %d pages", len(win.keys))
    print(f"smoke test: {len(win.keys)} pages opened", flush=True)
    win.close()
    QApplication.instance().quit()


if __name__ == "__main__":
    sys.exit(main())
