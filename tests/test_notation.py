"""The engine's own SAN and PGN code, checked against python-chess on random games."""
from __future__ import annotations

import random
import subprocess

import chess
import chess.pgn


def random_games(n: int, seed: int, max_plies: int = 300) -> list[chess.Board]:
    rng = random.Random(seed)
    games = []
    for _ in range(n):
        b = chess.Board()
        while not b.is_game_over() and b.ply() < max_plies:
            moves = list(b.legal_moves)
            # prefer castling and pawn moves, so that castling, promotions and en passant come up often
            castling = [m for m in moves if b.is_castling(m)]
            pawn = [m for m in moves if b.piece_type_at(m.from_square) == chess.PAWN]
            if castling and rng.random() < 0.5:
                b.push(rng.choice(castling))
            else:
                b.push(rng.choice(pawn if pawn and rng.random() < 0.35 else moves))
        games.append(b)
    return games


def engine_session(engine_path, commands: list[str]) -> list[str]:
    out = subprocess.run([str(engine_path)], input="\n".join(commands + ["quit"]) + "\n", capture_output=True,
                         text=True, timeout=300).stdout
    return out.splitlines()


def test_san_matches_python_chess(engine_path):
    games = random_games(80, seed=11)
    commands = []
    for g in games:
        commands += ["position startpos", "san " + " ".join(m.uci() for m in g.move_stack)]
    lines = [line for line in engine_session(engine_path, commands) if line.startswith("san")]
    assert len(lines) == len(games)
    promotions = castles = en_passant = 0
    for g, line in zip(games, lines):
        b = chess.Board()
        expected = []
        for m in g.move_stack:
            promotions += m.promotion is not None
            castles += b.is_castling(m)
            en_passant += b.is_en_passant(m)
            expected.append(b.san(m))
            b.push(m)
        assert line.split()[1:] == expected
    assert promotions > 10 and castles > 10 and en_passant > 3  # the interesting cases were covered


def test_engine_reads_pgn_written_by_python_chess(engine_path, tmp_path):
    games = random_games(30, seed=12)
    path = tmp_path / "games.pgn"
    with path.open("w", encoding="utf-8") as f:
        for i, g in enumerate(games):
            game = chess.pgn.Game.from_board(g)
            game.headers["Event"] = f'random "game" {i}'
            node = game.next()
            if node is not None:
                node.comment = "a comment with (parentheses) and a } brace inside quotes? no"
                node.nags.add(chess.pgn.NAG_GOOD_MOVE)
                if len(g.move_stack) > 3:
                    alt = list(chess.Board().legal_moves)[-1]
                    game.add_variation(alt).comment = "a variation"
            print(game, file=f, end="\n\n")
    lines = engine_session(engine_path, [f"pgn {path}"])
    summary = next(line for line in lines if "games," in line)
    total = sum(len(g.move_stack) for g in games)
    assert summary.endswith(f"pgn: {len(games)} games, {total} plies, 0 with errors")
    for k in (1, 7, 30):
        lines = engine_session(engine_path, [f"pgn {k} {path}"])
        fen = next(line for line in lines if "pgn: position" in line).split("position ", 1)[1]
        assert fen == games[k - 1].fen(en_passant="xfen")


def test_engine_reports_illegal_pgn_moves(engine_path, tmp_path):
    path = tmp_path / "bad.pgn"
    path.write_text('[Event "bad"]\n\n1. e4 e5 2. Ke3 *\n\n[Event "good"]\n\n1. d4 d5 *\n', encoding="utf-8")
    lines = engine_session(engine_path, [f"pgn {path}"])
    assert any("game 1: move 2: 'Ke3' is not a legal move" in line for line in lines)
    assert any(line.endswith("pgn: 2 games, 4 plies, 1 with errors") for line in lines)


def test_engine_san_of_its_own_legal_moves_parses_in_python_chess(engine_path):
    fen = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"
    lines = engine_session(engine_path, [f"position fen {fen}", "legal san"])
    sans = next(line for line in lines if "O-O" in line).split()
    board = chess.Board(fen)
    assert sorted(board.parse_san(s).uci() for s in sans) == sorted(m.uci() for m in board.legal_moves)
