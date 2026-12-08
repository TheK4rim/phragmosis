"""Download the small Syzygy tables the test-suite uses (about 1.2 MB in all).

    python scripts/fetch_syzygy_test_tables.py <folder>

The files come from the python-chess repository (data/syzygy/regular) and are
checked against the SHA-256 sums below, so a changed or damaged download fails
loudly. Afterwards run the tests with PHRAGMOSIS_SYZYGY_TEST=<folder>.
"""
from __future__ import annotations

import hashlib
import sys
import time
import urllib.request
from pathlib import Path

BASE = "https://raw.githubusercontent.com/niklasf/python-chess/master/data/syzygy/regular/"
SHA256 = {
    "KBNvK.rtbw": "76958da65bc243f2f0a16ceb83f1c00cbc4fb6d6e2f43d052c2f9d65bf16fee8",
    "KBNvK.rtbz": "cad874516a2327e63754b3faababc7dece1b949305f2944b2b5a3b137f92ecd3",
    "KBvK.rtbw": "bc0d8ab3560de9038460f0e8f61e3b7efd3e3d0327d19ae0387c0da7ddeb244d",
    "KBvK.rtbz": "6246c8a5c643eec9d4758d55ed843e31cc28a9b82a6f630c1c950d8b7755975b",
    "KNvK.rtbw": "9d3518b12df3d2006441df758bce31e961346e70a11920aaad75c647003bb6e7",
    "KNvK.rtbz": "0e49a0f2810a131c32fc14872e83044aa9810ce2c86df071851512077291fc25",
    "KPvK.rtbw": "63ad9e15cd0f5e91e42e6f669a9f6116ae9f9eabd85757e9fb28d2be6074aed9",
    "KPvK.rtbz": "f2469f063c9b5748b7b8a0e33d65e41be2090c397b4bcbedbeedbc5ff301b596",
    "KQvK.rtbw": "45c453e5113a714bd4ece1cb5ba78cf5d21dd8b06f89708675d164fbe9bd3b53",
    "KQvK.rtbz": "ad20819e947f38bf06865a888dbde488ee4a34d2aa64b5727e1882313b1273a3",
    "KQvKR.rtbw": "8cdbe3c8e098037875de5854c656f8afeadb8327c85b5b7b1cac81719afd3e2c",
    "KQvKR.rtbz": "0c15a2aaa3bdef39da4c26932006b5d38b55b8e3ad13e8a44815d63f84738618",
    "KRvK.rtbw": "37f8601644113dc83be9822913d6ecf75e5c8b7eeb11b7689c38a3ff986d2a48",
    "KRvK.rtbz": "9ce83c0f6204fcca761c4203a4644ad2993462749fa39ac27815a29dee740b20",
    "KRvKP.rtbw": "3968c2bfced3a5ecfbb54166ec13d4e7b70f3b03c495af4ae87cad2ec75a0749",
    "KRvKP.rtbz": "6d4b1389832854119df815ff89ed2cb0786e8887f000009f0db3484457f7f6ff",
}


def fetch(name: str, attempts: int = 4) -> bytes:
    for i in range(attempts):
        try:
            req = urllib.request.Request(BASE + name, headers={"User-Agent": "phragmosis-tests"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except OSError as e:
            if i == attempts - 1:
                raise
            print(f"  {name}: {e}; retrying", file=sys.stderr)
            time.sleep(2 ** (i + 1))
    raise AssertionError("unreachable")


def main(argv: list[str]) -> int:
    if len(argv) != 1 or argv[0].startswith("-"):
        print(__doc__)
        return 0 if argv and argv[0] in ("-h", "--help") else 2
    folder = Path(argv[0])
    folder.mkdir(parents=True, exist_ok=True)
    for name, digest in SHA256.items():
        path = folder / name
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
            continue
        data = fetch(name)
        got = hashlib.sha256(data).hexdigest()
        if got != digest:
            print(f"{name}: checksum mismatch (got {got})", file=sys.stderr)
            return 1
        path.write_bytes(data)
        print(f"{name}: {len(data)} bytes")
    print(f"{len(SHA256)} files ready in {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
