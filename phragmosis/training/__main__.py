"""Command-line front end for training and the model registry.

    python -m phragmosis.training hardware
    python -m phragmosis.training run --profile balanced --games 2000      (asks for confirmation)
    python -m phragmosis.training networks
    python -m phragmosis.training promote 7                                (asks for confirmation)
    python -m phragmosis.training rollback                                 (asks for confirmation)

Training and champion changes always need an explicit confirmation: either
type the confirmation word when asked, or pass --yes.
"""
from __future__ import annotations

import argparse
import json
import signal
import sys
import time

from ..core import paths
from ..core.db import Database
from ..core.logging_setup import setup_logging
from .hardware import detect
from .orchestrator import Event, SessionConfig, TrainingSession, data_budget_note
from .profiles import PROFILES, plan
from .registry import ModelRegistry, RegistryError


def _confirm(word: str, assume_yes: bool) -> bool:
    if assume_yes:
        return True
    if not sys.stdin.isatty():
        print(f"Not confirmed: run interactively and type {word}, or pass --yes.")
        return False
    answer = input(f"Type {word} to confirm (anything else cancels): ").strip()
    return answer == word


def cmd_hardware(_args) -> int:
    hw = detect()
    print(json.dumps(hw.to_dict(), indent=2))
    for key in PROFILES:
        print()
        print("\n".join(plan(hw, key).describe()))
    return 0


def cmd_networks(_args) -> int:
    reg = ModelRegistry(Database())
    for row in reg.list():
        print(f"#{row['id']:<4} {row['status']:<12} {row['name']:<32} hidden={row['hidden'] or '-':<5} "
              f"val_loss={row['val_loss'] if row['val_loss'] is not None else '-'}  {row['path'] or '(built in)'}")
    return 0


def cmd_runs(_args) -> int:
    db = Database()
    for r in db.query("SELECT * FROM training_runs ORDER BY id DESC LIMIT 50"):
        res = json.loads(r["result_json"] or "{}")
        v = res.get("validation") or {}
        print(f"run {r['id']:<4} {r['status']:<9} stage={r['stage'] or '-':<9} profile={r['profile']:<12} "
              f"started={r['started_at']} candidate={res.get('candidate_id', '-')} "
              f"validation={v.get('outcome', '-')}")
    return 0


def cmd_run(args) -> int:
    engine = paths.find_engine(args.engine)
    if engine is None:
        print("The phragmosis engine was not found; build it first (see README) or pass --engine.")
        return 2
    cfg = SessionConfig(
        profile=args.profile, games=args.games, nodes=args.nodes, hidden=args.hidden, epochs=args.epochs,
        batch=args.batch, lr=args.lr, wdl_lambda=args.wdl_lambda, wdl_scale=args.wdl_scale,
        use_all_data=not args.only_new_data, fine_tune=not args.from_scratch,
        validate=not args.no_validate, tc_base=args.tc_base, tc_increment=args.tc_inc,
        max_validation_games=args.max_validation_games, seed=args.seed, extra_data=args.extra_data or [],
    )
    hw = detect()
    db = Database()
    reg = ModelRegistry(db)
    champ = reg.champion()
    print("Training session")
    print("\n".join("  " + line for line in plan(hw, cfg.profile).describe()))
    print(f"  Self-play games: {cfg.games} at {cfg.nodes} nodes per move")
    print(f"  Network: {cfg.hidden} hidden neurons, {cfg.epochs} epochs")
    print(f"  Current champion: {champ['name']}")
    print("  Validation: " + (f"SPRT [{cfg.elo0}, {cfg.elo1}] at {cfg.tc_base:g}+{cfg.tc_increment:g}, "
                              f"at most {cfg.max_validation_games} games" if cfg.validate else "skipped"))
    print("  The result is registered as a candidate; the champion is never replaced automatically.")
    note = data_budget_note(cfg, plan(hw, cfg.profile))
    if note:
        print("  Note: " + note)
    if not _confirm("TRAIN", args.yes):
        print("Cancelled - nothing was started.")
        return 1

    def on_event(ev: Event) -> None:
        d = ev.data
        if ev.kind == "stage":
            print(f"[{d['index']}/{d['total']}] {d['stage']}", flush=True)
        elif ev.kind == "metrics":
            def f(v):
                return "n/a" if v is None else f"{v:.6f}"

            print(f"  epoch {d['epoch']}/{d['epochs']}: train_loss={f(d.get('train_loss'))} "
                  f"val_loss={f(d.get('val_loss'))} ({d.get('positions_per_s') or 0:.0f} positions/s)", flush=True)
        elif ev.kind == "progress" and d.get("stage") == "selfplay":
            print(f"  games {d['games']}/{d['games_total']}  positions {d['positions']} "
                  f"({d['positions_per_s']}/s)  W/D/L {d['white_wins']}/{d['draws']}/{d['black_wins']}", flush=True)
        elif ev.kind == "progress" and d.get("stage") == "validate" and "llr" in d:
            print(f"  games {d['games']}  +{d['wins']} ={d['draws']} -{d['losses']}  elo {d['elo']:+.1f} "
                  f"[{d['elo_low']:+.1f}, {d['elo_high']:+.1f}]  llr {d['llr']:.2f} "
                  f"({d['llr_lower']:.2f}, {d['llr_upper']:.2f})", flush=True)
        elif ev.kind in ("safety", "error") or (ev.kind == "progress" and "message" in d):
            print(f"  {ev.kind}: {d.get('message')}", flush=True)
        elif ev.kind == "finished":
            print(f"Session {d['status']}" + (f": {d['error']}" if d.get("error") else ""), flush=True)

    session = TrainingSession(db, engine, cfg, hardware=hw, on_event=on_event)
    interrupted = [0]

    def on_sigint(_s, _f):
        interrupted[0] += 1
        if interrupted[0] == 1:
            print("\nStopping gracefully (press Ctrl+C again for an emergency stop)...", flush=True)
            session.stop()
        else:
            session.emergency_stop()

    signal.signal(signal.SIGINT, on_sigint)
    session.start()
    while session.state not in ("finished", "stopped", "failed"):
        time.sleep(0.5)
    session.join()
    print(json.dumps(session.result, indent=2, default=str))
    return 0 if session.state == "finished" else 1


def cmd_promote(args) -> int:
    reg = ModelRegistry(Database())
    row = reg.get(args.id)
    print(f"Promote #{row['id']} {row['name']} (status {row['status']}) to champion?")
    if row["status"] != "approved":
        if not args.override:
            print("Only networks that passed validation (status 'approved') can be promoted; "
                  "pass --override to promote anyway.")
            return 1
        print("WARNING: this network has not passed validation against the current champion.")
    if not _confirm("PROMOTE", args.yes):
        print("Cancelled.")
        return 1
    try:
        reg.promote(args.id, user_confirmed=True, override_validation=args.override)
    except RegistryError as exc:
        print(f"Not promoted: {exc}")
        return 1
    print("Done.")
    return 0


def cmd_rollback(args) -> int:
    reg = ModelRegistry(Database())
    cur = reg.champion()
    print(f"Roll back the current champion #{cur['id']} {cur['name']} to its predecessor?")
    if not _confirm("ROLLBACK", args.yes):
        print("Cancelled.")
        return 1
    try:
        prev = reg.rollback(user_confirmed=True)
    except RegistryError as exc:
        print(f"Not rolled back: {exc}")
        return 1
    print(f"Champion is now #{prev} {reg.get(prev)['name']}.")
    return 0


def main(argv=None) -> int:
    setup_logging()
    ap = argparse.ArgumentParser(prog="python -m phragmosis.training", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("hardware", help="show detected hardware and the resource profiles").set_defaults(fn=cmd_hardware)
    sub.add_parser("networks", help="list registered networks").set_defaults(fn=cmd_networks)
    sub.add_parser("runs", help="list training runs").set_defaults(fn=cmd_runs)
    r = sub.add_parser("run", help="run a training session (asks for confirmation)")
    r.add_argument("--profile", choices=list(PROFILES), default="balanced")
    r.add_argument("--games", type=int, default=2000)
    r.add_argument("--nodes", type=int, default=5000)
    r.add_argument("--hidden", type=int, default=128)
    r.add_argument("--epochs", type=int, default=12)
    r.add_argument("--batch", type=int, default=16384, help="batch size of the CPU trainer (a GPU uses the profile's)")
    r.add_argument("--lr", type=float, default=0.001)
    r.add_argument("--lambda", dest="wdl_lambda", type=float, default=0.5)
    r.add_argument("--wdl-scale", type=float, default=0.0,
                   help="centipawns per logit of win probability for the targets (default: fitted on the data)")
    r.add_argument("--only-new-data", action="store_true", help="train only on this session's games")
    r.add_argument("--extra-data", nargs="*", help="additional record files or directories")
    r.add_argument("--from-scratch", action="store_true", help="do not start from the champion's weights")
    r.add_argument("--no-validate", action="store_true")
    r.add_argument("--tc-base", type=float, default=8.0)
    r.add_argument("--tc-inc", type=float, default=0.08)
    r.add_argument("--max-validation-games", type=int, default=2000)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--engine", default=None)
    r.add_argument("--yes", action="store_true", help="confirm without asking")
    r.set_defaults(fn=cmd_run)
    p = sub.add_parser("promote", help="make a validated network the champion (asks for confirmation)")
    p.add_argument("id", type=int)
    p.add_argument("--override", action="store_true", help="allow a network that has not passed validation")
    p.add_argument("--yes", action="store_true")
    p.set_defaults(fn=cmd_promote)
    rb = sub.add_parser("rollback", help="restore the previous champion (asks for confirmation)")
    rb.add_argument("--yes", action="store_true")
    rb.set_defaults(fn=cmd_rollback)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
