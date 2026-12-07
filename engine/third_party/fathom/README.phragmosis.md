# Fathom (vendored)

Syzygy tablebase probing code from <https://github.com/jdart1/Fathom>
(`src/tbprobe.c`, `src/tbprobe.h`, `src/tbchess.c`, `src/tbconfig.h`,
`src/stdendian.h` and `LICENSE`), copied unmodified from the `master` branch
in December 2026. Licence: MIT (see `LICENSE`), compatible with phragmosis'
GPL-3.0-or-later.

phragmosis compiles `tbprobe.c` as C++ (it includes `tbchess.c` itself) and
uses it only through `engine/src/syzygy.cpp`. The tablebase files themselves
are not included; users point the `SyzygyPath` option at their own copy.
