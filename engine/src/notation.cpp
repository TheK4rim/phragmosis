// phragmosis — standard algebraic notation (SAN) and PGN
// SPDX-License-Identifier: GPL-3.0-or-later
#include "notation.h"

#include <cctype>
#include <deque>
#include <sstream>

#include "movegen.h"

namespace phr::notation {

namespace {

constexpr char PieceLetters[] = "PNBRQK";

bool gives_mate(const Position& pos, Move m) {
    Position p = pos;
    StateInfo st;
    p.do_move(m, st);
    const bool mate = p.in_check() && MoveList<LEGAL>(p).size() == 0;
    p.undo_move(m);
    return mate;
}

PieceType piece_from_letter(char c) {
    switch (c) {
        case 'N': return KNIGHT;
        case 'B': return BISHOP;
        case 'R': return ROOK;
        case 'Q': return QUEEN;
        case 'K': return KING;
        default: return NO_PIECE_TYPE;
    }
}

std::string trim(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

bool is_result(const std::string& t) { return t == "1-0" || t == "0-1" || t == "1/2-1/2" || t == "*"; }

}  // namespace

// ------------------------------------------------------------------ SAN

std::string to_san(const Position& pos, Move m) {
    std::string s;
    const Square from = from_sq(m), to = to_sq(m);
    if (move_type(m) == CASTLING) {
        s = to > from ? "O-O" : "O-O-O";
    } else {
        const PieceType pt = type_of(pos.moved_piece(m));
        const bool capture = pos.capture(m);
        if (pt == PAWN) {
            if (capture) s += char('a' + file_of(from));
        } else {
            s += PieceLetters[pt];
            // Disambiguation among other legal moves of the same piece type to the same square
            bool ambiguous = false, sameFile = false, sameRank = false;
            for (const auto& em : MoveList<LEGAL>(pos)) {
                const Move o = em;
                if (o == m || to_sq(o) != to || from_sq(o) == from || type_of(pos.moved_piece(o)) != pt) continue;
                ambiguous = true;
                sameFile |= file_of(from_sq(o)) == file_of(from);
                sameRank |= rank_of(from_sq(o)) == rank_of(from);
            }
            if (ambiguous) {
                if (!sameFile) s += char('a' + file_of(from));
                else if (!sameRank) s += char('1' + rank_of(from));
                else s += square_to_string(from);
            }
        }
        if (capture) s += 'x';
        s += square_to_string(to);
        if (move_type(m) == PROMOTION) {
            s += '=';
            s += PieceLetters[promotion_type(m)];
        }
    }
    if (pos.gives_check(m)) s += gives_mate(pos, m) ? '#' : '+';
    return s;
}

Move parse_san(const Position& pos, const std::string& input) {
    std::string s = trim(input);
    // Strip check, mate and annotation suffixes, and an "e.p." marker
    if (s.size() > 4 && s.compare(s.size() - 4, 4, "e.p.") == 0) s = trim(s.substr(0, s.size() - 4));
    while (!s.empty() && (s.back() == '+' || s.back() == '#' || s.back() == '!' || s.back() == '?')) s.pop_back();
    if (s.empty()) return MOVE_NONE;

    if (s == "O-O" || s == "0-0" || s == "O-O-O" || s == "0-0-0") {
        const bool kingSide = s.size() == 3;
        for (const auto& em : MoveList<LEGAL>(pos)) {
            const Move m = em;
            if (move_type(m) == CASTLING && (to_sq(m) > from_sq(m)) == kingSide) return m;
        }
        return MOVE_NONE;
    }

    PieceType pt = PAWN;
    size_t i = 0;
    if (piece_from_letter(s[0]) != NO_PIECE_TYPE) pt = piece_from_letter(s[i++]);

    // Promotion suffix: "=Q" or "Q"
    PieceType promo = NO_PIECE_TYPE;
    if (s.size() >= 2 && piece_from_letter(s.back()) != NO_PIECE_TYPE && piece_from_letter(s.back()) != KING &&
        (s[s.size() - 2] == '=' || std::isdigit(static_cast<unsigned char>(s[s.size() - 2])))) {
        promo = piece_from_letter(s.back());
        s.pop_back();
        if (!s.empty() && s.back() == '=') s.pop_back();
    }
    // Destination: the last two characters
    if (s.size() < i + 2) return MOVE_NONE;
    const char tf = s[s.size() - 2], tr = s[s.size() - 1];
    if (tf < 'a' || tf > 'h' || tr < '1' || tr > '8') return MOVE_NONE;
    const Square to = make_square(tf - 'a', tr - '1');
    // Between the piece letter and the destination: optional origin file/rank and 'x' (or ':')
    int fromFile = -1, fromRank = -1;
    bool captureMarked = false;
    for (size_t k = i; k < s.size() - 2; ++k) {
        const char c = s[k];
        if (c >= 'a' && c <= 'h' && fromFile < 0) fromFile = c - 'a';
        else if (c >= '1' && c <= '8' && fromRank < 0) fromRank = c - '1';
        else if ((c == 'x' || c == ':') && !captureMarked) captureMarked = true;
        else if (c == '-') continue;  // long algebraic "Ng1-f3"
        else return MOVE_NONE;
    }

    Move found = MOVE_NONE;
    for (const auto& em : MoveList<LEGAL>(pos)) {
        const Move m = em;
        if (move_type(m) == CASTLING || to_sq(m) != to) continue;
        if (type_of(pos.moved_piece(m)) != pt) continue;
        if (fromFile >= 0 && file_of(from_sq(m)) != fromFile) continue;
        if (fromRank >= 0 && rank_of(from_sq(m)) != fromRank) continue;
        if (move_type(m) == PROMOTION) {
            if (promo == NO_PIECE_TYPE || promotion_type(m) != promo) continue;
        } else if (promo != NO_PIECE_TYPE)
            continue;
        if (captureMarked && !pos.capture(m)) continue;
        if (found != MOVE_NONE) return MOVE_NONE;  // ambiguous
        found = m;
    }
    return found;
}

// ------------------------------------------------------------------ PGN

std::string PgnGame::tag(const std::string& name) const {
    for (const auto& [k, v] : tags)
        if (k == name) return v;
    return "";
}

void PgnGame::set_tag(const std::string& name, const std::string& value) {
    for (auto& [k, v] : tags)
        if (k == name) {
            v = value;
            return;
        }
    tags.emplace_back(name, value);
}

bool PgnReader::read_line(std::string& line) {
    if (hasPending) {
        line = std::move(pending);
        hasPending = false;
        return true;
    }
    if (!std::getline(in, line)) return false;
    if (!line.empty() && line.back() == '\r') line.pop_back();
    return true;
}

bool PgnReader::next(PgnGame& game) {
    game = PgnGame{};
    std::string line;
    // Tag section (blank lines and escape lines before it are skipped)
    bool any = false;
    while (read_line(line)) {
        const std::string t = trim(line);
        if (t.empty() || t[0] == '%') {
            if (any) break;
            continue;
        }
        if (t[0] != '[') {
            pending = line;
            hasPending = true;
            break;
        }
        any = true;
        // [Name "Value"]
        size_t p = 1;
        while (p < t.size() && std::isspace(static_cast<unsigned char>(t[p]))) ++p;
        size_t q = p;
        while (q < t.size() && !std::isspace(static_cast<unsigned char>(t[q])) && t[q] != '"' && t[q] != ']') ++q;
        const std::string name = t.substr(p, q - p);
        std::string value;
        const size_t open = t.find('"', q);
        if (open != std::string::npos) {
            for (size_t k = open + 1; k < t.size(); ++k) {
                if (t[k] == '\\' && k + 1 < t.size()) value += t[++k];
                else if (t[k] == '"') break;
                else value += t[k];
            }
        }
        if (!name.empty()) game.set_tag(name, value);
    }

    // Start position
    const std::string fen = game.tag("FEN");
    if (!fen.empty()) game.startFen = fen;
    Position pos;
    std::deque<StateInfo> states(1);  // a deque keeps the addresses of earlier states stable
    pos.set(game.startFen, &states.back());
    {
        std::string why;
        if (!pos.pos_is_ok(&why)) {
            game.error = "invalid FEN tag: " + why;
            pos.set(StartFEN, &states.back());
        }
    }

    // Movetext, until the result or the next tag section
    bool movetext = false, done = false;
    int braceDepth = 0, variationDepth = 0;
    while (!done && read_line(line)) {
        if (!line.empty() && line[0] == '%') continue;
        const std::string t = trim(line);
        if (braceDepth == 0 && variationDepth == 0 && !t.empty() && t[0] == '[') {
            pending = line;  // the next game's tags: this game ended without a result token
            hasPending = true;
            break;
        }
        if (!t.empty()) movetext = true;
        size_t k = 0;
        while (k < line.size() && !done) {
            const char c = line[k];
            if (braceDepth > 0) {
                if (c == '}') --braceDepth;
                ++k;
                continue;
            }
            if (c == '{') {
                ++braceDepth;
                ++k;
                continue;
            }
            if (c == ';') break;  // comment to the end of the line
            if (c == '(') {
                ++variationDepth;
                ++k;
                continue;
            }
            if (c == ')') {
                if (variationDepth > 0) --variationDepth;
                ++k;
                continue;
            }
            if (std::isspace(static_cast<unsigned char>(c))) {
                ++k;
                continue;
            }
            // A token: up to whitespace or a delimiter
            size_t e = k;
            while (e < line.size() && !std::isspace(static_cast<unsigned char>(line[e])) && line[e] != '{' &&
                   line[e] != '}' && line[e] != '(' && line[e] != ')' && line[e] != ';')
                ++e;
            std::string tok = line.substr(k, e - k);
            k = e;
            if (variationDepth > 0) continue;
            if (tok[0] == '$') continue;  // NAG
            if (is_result(tok)) {
                game.result = tok;
                done = true;
                break;
            }
            // Move numbers: "12." "12..." or "12...e5"
            size_t d = 0;
            while (d < tok.size() && std::isdigit(static_cast<unsigned char>(tok[d]))) ++d;
            if (d > 0 && d < tok.size() && tok[d] == '.') {
                while (d < tok.size() && tok[d] == '.') ++d;
                tok = tok.substr(d);
                if (tok.empty()) continue;
            } else if (d == tok.size()) {
                continue;  // a bare number
            }
            while (!tok.empty() && tok[0] == '.') tok.erase(0, 1);
            if (tok.empty() || tok == "!" || tok == "?" || tok == "!!" || tok == "??" || tok == "!?" || tok == "?!")
                continue;
            if (!game.error.empty()) continue;  // after an error the rest of the main line is skipped
            const Move m = parse_san(pos, tok);
            if (m == MOVE_NONE) {
                game.error = "move " + std::to_string(game.moves.size() / 2 + 1) + ": '" + tok +
                             "' is not a legal move in " + pos.fen();
                continue;
            }
            game.moves.push_back(m);
            states.emplace_back();
            pos.do_move(m, states.back());
        }
    }
    if (!game.tags.empty() && game.result == "*" && !game.tag("Result").empty()) game.result = game.tag("Result");
    return any || movetext;
}

std::string write_pgn(const PgnGame& game) {
    static const char* Roster[] = {"Event", "Site", "Date", "Round", "White", "Black", "Result"};
    std::ostringstream out;
    auto escape = [](const std::string& v) {
        std::string r;
        for (char c : v) {
            if (c == '\\' || c == '"') r += '\\';
            r += c;
        }
        return r;
    };
    for (const char* name : Roster) {
        std::string v = game.tag(name);
        if (std::string(name) == "Result") v = game.result;
        if (v.empty()) v = std::string(name) == "Date" ? "????.??.??" : "?";
        out << '[' << name << " \"" << escape(v) << "\"]\n";
    }
    const bool customStart = game.startFen != StartFEN;
    for (const auto& [k, v] : game.tags) {
        bool inRoster = false;
        for (const char* name : Roster) inRoster |= k == name;
        if (inRoster || k == "FEN" || k == "SetUp") continue;
        out << '[' << k << " \"" << escape(v) << "\"]\n";
    }
    if (customStart) out << "[SetUp \"1\"]\n[FEN \"" << escape(game.startFen) << "\"]\n";
    out << '\n';

    Position pos;
    std::vector<StateInfo> states(game.moves.size() + 1);
    pos.set(game.startFen, &states[0]);
    std::string lineBuf;
    auto emit = [&](const std::string& tok) {
        if (!lineBuf.empty() && lineBuf.size() + 1 + tok.size() > 79) {
            out << lineBuf << '\n';
            lineBuf.clear();
        }
        if (!lineBuf.empty()) lineBuf += ' ';
        lineBuf += tok;
    };
    int moveNo = (pos.game_ply() / 2) + 1;
    for (size_t i = 0; i < game.moves.size(); ++i) {
        const Move m = game.moves[i];
        std::string tok;
        if (pos.side_to_move() == WHITE) tok = std::to_string(moveNo) + ". ";
        else if (i == 0) tok = std::to_string(moveNo) + "... ";
        tok += to_san(pos, m);
        emit(tok);
        if (pos.side_to_move() == BLACK) ++moveNo;
        pos.do_move(m, states[i + 1]);
    }
    emit(game.result);
    out << lineBuf << '\n';
    return out.str();
}

}  // namespace phr::notation
