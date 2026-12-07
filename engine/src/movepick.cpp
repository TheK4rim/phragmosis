// phragmosis — staged move ordering
// SPDX-License-Identifier: GPL-3.0-or-later
#include "movepick.h"

#include <algorithm>
#include <limits>

namespace phr {

namespace {

enum Stages {
    MAIN_TT, CAPTURE_INIT, GOOD_CAPTURE, REFUTATION, QUIET_INIT, QUIET, BAD_CAPTURE,
    EVASION_TT, EVASION_INIT, EVASION,
    PROBCUT_TT, PROBCUT_INIT, PROBCUT,
    QSEARCH_TT, QCAPTURE_INIT, QCAPTURE, QCHECK_INIT, QCHECK
};

// Sort moves in descending order up to and including a given limit; moves
// below the limit keep an unspecified order (they are rarely reached).
void partial_insertion_sort(ExtMove* begin, ExtMove* end, int limit) {
    for (ExtMove *sortedEnd = begin, *p = begin + 1; p < end; ++p) {
        if (p->value >= limit) {
            ExtMove tmp = *p, *q;
            *p = *++sortedEnd;
            for (q = sortedEnd; q != begin && (q - 1)->value < tmp.value; --q) *q = *(q - 1);
            *q = tmp;
        }
    }
}

ExtMove* pick_best(ExtMove* begin, ExtMove* end) {
    std::swap(*begin, *std::max_element(begin, end));
    return begin;
}

}  // namespace

MovePicker::MovePicker(const Position& p, Move ttm, int d, const ButterflyHistory* mh, const CaptureHistory* ch,
                       const PieceToHistory** cont, Move counter, const Move* killers)
    : pos(p), mainHistory(mh), captureHistory(ch), continuationHistory(cont), ttMove(ttm),
      refutations{{killers[0], 0}, {killers[1], 0}, {counter, 0}}, depth(d) {
    stage = (pos.checkers() ? EVASION_TT : MAIN_TT) + !(ttm && pos.pseudo_legal(ttm));
}

MovePicker::MovePicker(const Position& p, Move ttm, int d, const ButterflyHistory* mh, const CaptureHistory* ch,
                       const PieceToHistory** cont)
    : pos(p), mainHistory(mh), captureHistory(ch), continuationHistory(cont), ttMove(ttm), depth(d) {
    // The TT move is only usable if this node would generate it anyway:
    // evasions in check, captures, and quiet checks at the first ply.
    const bool usable = ttm && pos.pseudo_legal(ttm) &&
                        (pos.checkers() || pos.capture_or_promotion(ttm) || (d == 0 && pos.gives_check(ttm)));
    if (!usable) ttMove = MOVE_NONE;
    stage = (pos.checkers() ? EVASION_TT : QSEARCH_TT) + !ttMove;
}

MovePicker::MovePicker(const Position& p, Move ttm, Value th, const CaptureHistory* ch)
    : pos(p), captureHistory(ch), ttMove(ttm), threshold(th) {
    stage = PROBCUT_TT + !(ttm && pos.capture(ttm) && pos.pseudo_legal(ttm) && pos.see_ge(ttm, threshold));
}

template <GenType Type>
void MovePicker::score() {
    for (auto& m : *this) {
        if constexpr (Type == CAPTURES) {
            const PieceType captured = move_type(m) == EN_PASSANT ? PAWN : type_of(pos.piece_on(to_sq(m)));
            m.value = 7 * SeeValue[captured] + (*captureHistory).table[pos.moved_piece(m)][to_sq(m)][captured];
            if (move_type(m) == PROMOTION) m.value += 7 * SeeValue[QUEEN];
        } else if constexpr (Type == QUIETS) {
            const Piece pc = pos.moved_piece(m);
            const Square to = to_sq(m);
            m.value = 2 * (*mainHistory).table[pos.side_to_move()][from_to(m)];
            m.value += 2 * continuationHistory[0]->table[pc][to];
            m.value += continuationHistory[1]->table[pc][to];
            m.value += continuationHistory[3]->table[pc][to];
            if (move_type(m) == PROMOTION) m.value -= 20000;  // under-promotions last
        } else {  // EVASIONS
            if (pos.capture_or_promotion(m)) {
                const PieceType captured = move_type(m) == EN_PASSANT ? PAWN : type_of(pos.piece_on(to_sq(m)));
                m.value = SeeValue[captured] - int(type_of(pos.moved_piece(m))) + (1 << 28);
            } else {
                m.value = (*mainHistory).table[pos.side_to_move()][from_to(m)] +
                          continuationHistory[0]->table[pos.moved_piece(m)][to_sq(m)];
            }
        }
    }
}

Move MovePicker::next_move(bool skipQuiets) {
top:
    switch (stage) {
        case MAIN_TT:
        case EVASION_TT:
        case QSEARCH_TT:
        case PROBCUT_TT:
            ++stage;
            return ttMove;

        case CAPTURE_INIT:
        case PROBCUT_INIT:
        case QCAPTURE_INIT:
            cur = endBadCaptures = moves;
            endMoves = generate<CAPTURES>(pos, cur);
            score<CAPTURES>();
            partial_insertion_sort(cur, endMoves, std::numeric_limits<int>::min());
            ++stage;
            goto top;

        case GOOD_CAPTURE:
            while (cur < endMoves) {
                if (cur->move != ttMove) {
                    // Losing captures are postponed to the end
                    if (pos.see_ge(cur->move, -cur->value / 18)) return (cur++)->move;
                    *endBadCaptures++ = *cur;
                }
                ++cur;
            }
            // Prepare refutations (killers + counter move), skipping duplicates
            cur = std::begin(refutations);
            endMoves = std::end(refutations);
            if (refutations[2].move == refutations[0].move || refutations[2].move == refutations[1].move) --endMoves;
            ++stage;
            [[fallthrough]];

        case REFUTATION:
            while (cur < endMoves) {
                const Move m = (cur++)->move;
                if (m != MOVE_NONE && m != ttMove && !pos.capture_or_promotion(m) && pos.pseudo_legal(m)) return m;
            }
            ++stage;
            [[fallthrough]];

        case QUIET_INIT:
            if (!skipQuiets) {
                cur = endBadCaptures;
                endMoves = generate<QUIETS>(pos, cur);
                score<QUIETS>();
                partial_insertion_sort(cur, endMoves, -3000 * depth);
            }
            ++stage;
            [[fallthrough]];

        case QUIET:
            if (!skipQuiets) {
                while (cur < endMoves) {
                    const Move m = (cur++)->move;
                    if (m != ttMove && m != refutations[0].move && m != refutations[1].move && m != refutations[2].move)
                        return m;
                }
            }
            cur = moves;  // bad captures start at the beginning of the array
            endMoves = endBadCaptures;
            ++stage;
            [[fallthrough]];

        case BAD_CAPTURE:
            while (cur < endMoves) {
                const Move m = (cur++)->move;
                if (m != ttMove) return m;
            }
            return MOVE_NONE;

        case EVASION_INIT:
            cur = moves;
            endMoves = generate<EVASIONS>(pos, cur);
            score<EVASIONS>();
            ++stage;
            [[fallthrough]];

        case EVASION:
            while (cur < endMoves) {
                const Move m = pick_best(cur++, endMoves)->move;
                if (m != ttMove) return m;
            }
            return MOVE_NONE;

        case PROBCUT:
            while (cur < endMoves) {
                const Move m = pick_best(cur++, endMoves)->move;
                if (m != ttMove && pos.see_ge(m, threshold)) return m;
            }
            return MOVE_NONE;

        case QCAPTURE:
            while (cur < endMoves) {
                const Move m = pick_best(cur++, endMoves)->move;
                if (m != ttMove) return m;
            }
            // Only the first quiescence ply also tries quiet checking moves
            if (depth != 0) return MOVE_NONE;
            ++stage;
            [[fallthrough]];

        case QCHECK_INIT: {
            cur = moves;
            ExtMove* last = generate<QUIETS>(pos, cur);
            endMoves = std::remove_if(cur, last, [&](const ExtMove& em) { return em.move == ttMove || !pos.gives_check(em.move); });
            score<QUIETS>();
            partial_insertion_sort(cur, endMoves, std::numeric_limits<int>::min());
            ++stage;
            [[fallthrough]];
        }

        case QCHECK:
            if (cur < endMoves) return (cur++)->move;
            return MOVE_NONE;
    }
    assert(false);
    return MOVE_NONE;
}

}  // namespace phr
