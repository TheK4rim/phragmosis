// phragmosis — standard algebraic notation (SAN) and PGN
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <istream>
#include <string>
#include <utility>
#include <vector>

#include "position.h"

namespace phr::notation {

// SAN of a legal move, with "+" or "#" when it gives check or mate.
std::string to_san(const Position& pos, Move m);

// The legal move a SAN string describes, or MOVE_NONE when it describes no
// legal move or more than one. Accepts the usual variants: check, mate and
// annotation suffixes (+ # ! ?), "0-0" for castling, a promotion without "="
// and over-specified origins ("Ng1f3").
Move parse_san(const Position& pos, const std::string& san);

struct PgnGame {
    std::vector<std::pair<std::string, std::string>> tags;  // in file order
    std::string startFen = StartFEN;
    std::vector<Move> moves;     // main line only; variations and comments are skipped
    std::string result = "*";
    std::string error;           // empty when every move of the main line was read

    std::string tag(const std::string& name) const;  // "" when missing
    void set_tag(const std::string& name, const std::string& value);
};

// Reads PGN games one by one: tag pairs (with \" and \\ escapes), move
// numbers, SAN moves, {comments}, ; comments, (nested variations), $NAGs,
// %-escape lines and results. A FEN tag sets the start position.
class PgnReader {
   public:
    explicit PgnReader(std::istream& input) : in(input) {}
    // Fills `game` with the next game; false at the end of the input.
    bool next(PgnGame& game);

   private:
    bool read_line(std::string& line);
    std::istream& in;
    std::string pending;
    bool hasPending = false;
};

// Export-format PGN: the seven-tag roster first, then the other tags, then
// numbered SAN moves in lines of at most 80 characters and the result.
std::string write_pgn(const PgnGame& game);

}  // namespace phr::notation
