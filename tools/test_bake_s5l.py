#!/usr/bin/env python3
"""Host-only regression tests for tools/bake_s5l.py .CUBE parsing (no QEMU, no camera).

Covers Resolve-style cube keywords that DaVinci Resolve and many film-emulation packs emit:
  - LUT_3D_INPUT_RANGE / LUT_1D_INPUT_RANGE (used to crash with ValueError: int('1.0'))
  - LUT_1D_SIZE shaper + LUT_3D_SIZE table (the shaper used to be silently skipped)
  - pure 1D cubes (used to fail with "expected 4913 RGB triplets")
and guards the pre-existing behaviour of plain 3D cubes and Adobe DOMAIN_MIN / DOMAIN_MAX.

Usage:
    python3 tools/test_bake_s5l.py
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS_DIR))

import bake_s5l  # noqa: E402

FAILS: list[str] = []


def check(cond: bool, msg: str) -> None:
    print(f"  [{'PASS' if cond else 'FAIL'}] {msg}")
    if not cond:
        FAILS.append(msg)


def write_cube(path: Path, header: list[str], shaper: list[float] | None, n3: int | None, fn3=None) -> Path:
    lines = ['TITLE "test"'] + header
    if shaper is not None:
        lines += [f"{v:.6f} {v:.6f} {v:.6f}" for v in shaper]
    if n3:
        fn3 = fn3 or (lambda r, g, b: (r, g, b))
        d = float(n3 - 1)
        for bi in range(n3):
            for gi in range(n3):
                for ri in range(n3):
                    r, g, b = fn3(ri / d, gi / d, bi / d)
                    lines.append(f"{r:.6f} {g:.6f} {b:.6f}")
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    return path


def max_err(lut_n: int, triplets, ref) -> float:
    d = float(lut_n - 1)
    worst = 0.0
    for idx, (r, g, b) in enumerate(triplets):
        ri, gi, bi = idx % lut_n, (idx // lut_n) % lut_n, idx // (lut_n * lut_n)
        er = ref(ri / d, gi / d, bi / d)
        worst = max(worst, abs(r - er[0]), abs(g - er[1]), abs(b - er[2]))
    return worst


def expect_error(path: Path, needle: str, msg: str) -> None:
    try:
        bake_s5l.load_cube_or_vlt(path)
    except ValueError as exc:
        check(needle in str(exc), f"{msg} ({exc})")
        return
    check(False, f"{msg} (no error raised)")


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        ident = lambda r, g, b: (r, g, b)  # noqa: E731

        print("[1] Plain 3D cube is returned unchanged")
        n, tri, title = bake_s5l.load_cube_or_vlt(write_cube(t / "plain.cube", ["LUT_3D_SIZE 9"], None, 9))
        check(n == 9 and title == "test" and max_err(n, tri, ident) < 1e-6, "9^3 identity grid, title kept")

        print("[2] LUT_3D_INPUT_RANGE 0.0 1.0 parses (used to raise int('1.0'))")
        n, tri, _ = bake_s5l.load_cube_or_vlt(
            write_cube(t / "rng1.cube", ["LUT_3D_SIZE 9", "LUT_3D_INPUT_RANGE 0.0 1.0"], None, 9))
        check(n == 9 and max_err(n, tri, ident) < 1e-6, "default range keeps the grid as-is")

        print("[3] LUT_3D_INPUT_RANGE 0.0 2.0 remaps the input")
        n, tri, _ = bake_s5l.load_cube_or_vlt(
            write_cube(t / "rng2.cube", ["LUT_3D_SIZE 9", "LUT_3D_INPUT_RANGE 0.0 2.0"], None, 9))
        check(max_err(n, tri, lambda r, g, b: (r / 2, g / 2, b / 2)) < 1e-6, "identity over [0, 2] -> x / 2")

        print("[4] Adobe DOMAIN_MIN / DOMAIN_MAX still remaps the 3D input")
        n, tri, _ = bake_s5l.load_cube_or_vlt(write_cube(
            t / "dom.cube", ["LUT_3D_SIZE 9", "DOMAIN_MIN 0 0 0", "DOMAIN_MAX 2 2 2"], None, 9))
        check(max_err(n, tri, lambda r, g, b: (r / 2, g / 2, b / 2)) < 1e-6, "DOMAIN_MAX 2 -> x / 2")

        print("[5] Resolve 1D shaper + 3D table is applied, not skipped")
        sq = [(i / 1023.0) ** 2 for i in range(1024)]
        n, tri, _ = bake_s5l.load_cube_or_vlt(write_cube(
            t / "shaper.cube", ["LUT_1D_SIZE 1024", "LUT_3D_SIZE 17"], sq, 17))
        check(n == bake_s5l.CUBE_COMPOSITE_GRID, f"composite grid is {bake_s5l.CUBE_COMPOSITE_GRID}^3")
        check(max_err(n, tri, lambda r, g, b: (r * r, g * g, b * b)) < 2e-3, "x^2 shaper + identity 3D -> x^2")

        print("[6] Shaper with LUT_1D_INPUT_RANGE and a non-identity 3D table")
        lin = [i / 255.0 for i in range(256)]
        inv = lambda r, g, b: (1 - r, 1 - g, 1 - b)  # noqa: E731
        n, tri, _ = bake_s5l.load_cube_or_vlt(write_cube(
            t / "shaper_rng.cube",
            ["LUT_1D_SIZE 256", "LUT_1D_INPUT_RANGE 0.0 2.0", "LUT_3D_SIZE 9"], lin, 9, inv))
        check(max_err(n, tri, lambda r, g, b: (1 - r / 2, 1 - g / 2, 1 - b / 2)) < 2e-3,
              "1D range [0, 2] then inverted 3D -> 1 - x / 2")

        print("[7] Pure 1D cube (no LUT_3D_SIZE)")
        gam = [(i / 4095.0) ** (1 / 2.2) for i in range(4096)]
        n, tri, _ = bake_s5l.load_cube_or_vlt(write_cube(t / "only1d.cube", ["LUT_1D_SIZE 4096"], gam, None))
        check(max_err(n, tri, lambda r, g, b: (r ** (1 / 2.2), g ** (1 / 2.2), b ** (1 / 2.2))) < 2e-3,
              "gamma 1/2.2 1D cube -> x^(1/2.2)")

        print("[8] Clear errors instead of wrong colours")
        expect_error(write_cube(t / "short.cube", ["LUT_1D_SIZE 16", "LUT_3D_SIZE 9"], [0.0] * 16, None),
                     "16 1D rows + 9^3 3D rows", "missing 3D rows name both tables")
        expect_error(write_cube(t / "badrng.cube", ["LUT_3D_SIZE 9", "LUT_3D_INPUT_RANGE 1.0 1.0"], None, 9),
                     "LUT_3D_INPUT_RANGE", "empty input range is rejected")
        expect_error(write_cube(t / "badsize.cube", ["LUT_3D_SIZE 1.5"], None, None),
                     "invalid LUT_3D_SIZE", "non-integer LUT_3D_SIZE is rejected")

        print("[9] CLI bakes a Resolve-style cube with --input")
        out = t / "SHAPER.S5L"
        r = subprocess.run(
            [sys.executable, str(TOOLS_DIR / "bake_s5l.py"), "--input", str(t / "shaper_rng.cube"), "--out", str(out)],
            capture_output=True, text=True)
        check(r.returncode == 0 and out.stat().st_size == bake_s5l.S5L_TOTAL_SIZE,
              f"bake_s5l.py --input exits 0 and writes {bake_s5l.S5L_TOTAL_SIZE} B ({r.stderr.strip()[-120:]})")

    print(f"\n{'ALL PASS' if not FAILS else f'{len(FAILS)} FAILED'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
