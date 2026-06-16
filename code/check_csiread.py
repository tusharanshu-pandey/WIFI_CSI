"""
2-minute sanity check: does csiread load the Widar .dat files cleanly?

Widar 3.0 .dat files are Intel-5300 CSI. We don't care about the science here,
only: (1) csiread parses them without error, (2) the array shape is the expected
[packets x 30 subcarriers x 3 rx antennas x 1 tx], and (3) the values look sane
(non-empty, not all zeros, no NaN/Inf).

Usage:
    pip install csiread numpy
    python check_csiread.py                # auto-find a few .dat files under ../
    python check_csiread.py path/to/file.dat [more.dat ...]
"""

import sys
import glob
import os

import numpy as np

try:
    import csiread
except ImportError:
    sys.exit("csiread not installed. Run:  pip install csiread")


def find_samples(n=5):
    """Grab a few .dat files from the dataset folders next to the repo root."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    files = sorted(glob.glob(os.path.join(root, "**", "*.dat"), recursive=True))
    return files[:n]


def check_one(path):
    print(f"\n=== {os.path.basename(path)} ===")
    print(f"    file size: {os.path.getsize(path):,} bytes")

    # Intel 5300: 3 rx antennas, 1 tx stream. pl_size=0 -> don't parse payload.
    data = csiread.Intel(path, nrxnum=3, ntxnum=1, pl_size=0)
    data.read()

    csi = data.csi  # complex array: [packets, 30 subcarriers, nrxnum, ntxnum]
    print(f"    packets read : {csi.shape[0]}")
    print(f"    csi shape    : {csi.shape}  (packets, subcarriers, rx, tx)")
    print(f"    dtype        : {csi.dtype}")

    ok = True
    if csi.shape[0] == 0:
        print("    [WARN] zero packets parsed -- empty or unreadable file")
        ok = False
    if csi.shape[1:] != (30, 3, 1):
        print(f"    [WARN] unexpected subcarrier/antenna layout: {csi.shape[1:]}")
        ok = False

    if csi.size:
        amp = np.abs(csi)
        finite = np.isfinite(amp)
        print(f"    amplitude    : min={amp[finite].min():.2f} "
              f"max={amp[finite].max():.2f} mean={amp[finite].mean():.2f}")
        if not finite.all():
            print(f"    [WARN] {(~finite).sum()} non-finite values (NaN/Inf)")
            ok = False
        if np.allclose(amp, 0):
            print("    [WARN] all-zero CSI -- suspicious")
            ok = False

    print(f"    -> {'OK' if ok else 'PROBLEM'}")
    return ok


def main():
    paths = sys.argv[1:] or find_samples()
    if not paths:
        sys.exit("No .dat files given and none found under the repo. "
                 "Pass paths explicitly.")

    results = []
    for p in paths:
        try:
            results.append(check_one(p))
        except Exception as e:
            print(f"\n=== {os.path.basename(p)} ===")
            print(f"    [ERROR] {type(e).__name__}: {e}")
            results.append(False)

    n_ok = sum(results)
    print(f"\nSummary: {n_ok}/{len(results)} files loaded cleanly.")
    sys.exit(0 if n_ok == len(results) else 1)


if __name__ == "__main__":
    main()
