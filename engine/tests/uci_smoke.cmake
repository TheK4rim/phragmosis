# phragmosis — UCI smoke test, run by ctest:
#   cmake -DENGINE=/path/to/phragmosis -P uci_smoke.cmake
# Feeds a scripted UCI session to the engine and checks the protocol output.
# SPDX-License-Identifier: GPL-3.0-or-later
if(NOT ENGINE)
  message(FATAL_ERROR "ENGINE not set")
endif()

set(script "${CMAKE_CURRENT_BINARY_DIR}/phragmosis_uci_smoke_input.txt")
file(WRITE "${script}" "uci
isready
setoption name Hash value 16
setoption name Threads value 2
ucinewgame
position startpos moves e2e4 e7e5
go depth 9
wait
position fen 6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1
go depth 6
wait
position fen 7k/7P/6K1/8/3B4/8/8/8 b - - 0 1
go depth 3
wait
setoption name Threads value 1
setoption name MultiPV value 3
position startpos
go depth 6
wait
setoption name MultiPV value 1
position startpos moves e2e4
go movetime 200
wait
position startpos
go wtime 2000 btime 2000 winc 20 binc 20
wait
perft 3
eval
quit
")

execute_process(COMMAND "${ENGINE}" INPUT_FILE "${script}" OUTPUT_VARIABLE out ERROR_VARIABLE err
                RESULT_VARIABLE rc TIMEOUT 120)
if(NOT rc EQUAL 0)
  message(FATAL_ERROR "engine exited with ${rc}\n${out}\n${err}")
endif()

set(expect
  "id name phragmosis"
  "uciok"
  "readyok"
  "info depth 9 [^\n]* pv "
  "score mate 1 [^\n]* pv d1d8"
  "bestmove d1d8"
  "info depth 0 [^\n]*score mate 0"
  "bestmove \\(none\\)"
  "multipv 3 score cp"
  "Nodes searched: 8902"
  "(Handcrafted|NNUE) evaluation"
)
foreach(pattern IN LISTS expect)
  if(NOT out MATCHES "${pattern}")
    message(FATAL_ERROR "UCI smoke test: expected output matching '${pattern}' not found.\nOutput:\n${out}")
  endif()
endforeach()

string(REGEX MATCHALL "bestmove [a-h][1-8][a-h][1-8][qrbn]?" moves "${out}")
list(LENGTH moves n)
if(n LESS 5)
  message(FATAL_ERROR "UCI smoke test: expected at least 5 real best moves, got ${n}.\nOutput:\n${out}")
endif()
message(STATUS "UCI smoke test passed (${n} best moves)")
