"""Compare the result tables with the reference tables in expected/.

Usage: python check_results.py [tolerance]   (default 0.0005)
The 50-component test depends on the linear algebra library, so its limit is 0.003.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common import RESULTS

tol = float(sys.argv[1]) if len(sys.argv) > 1 else 5e-4
expected = Path(__file__).resolve().parent.parent / "expected"
bad = 0
for ref in sorted(expected.rglob("*.csv")):
    name = ref.relative_to(expected)
    if name.name == "paper_numbers.csv":
        continue
    if not (RESULTS / name).exists():
        print("NOT RUN ", name)
        continue
    a, b = pd.read_csv(ref), pd.read_csv(RESULTS / name)
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        print("DIFFERENT SHAPE", name)
        bad += 1
        continue
    num = a.select_dtypes("number").columns
    gap = np.nanmax(np.abs(a[num].values - b[num].values)) if len(num) else 0
    text = [c for c in a if c not in num]
    same = a[text].fillna("").equals(b[text].fillna(""))
    limit = max(tol, 3e-3) if name.name == "extra_tests.csv" else tol
    ok = same and gap <= limit
    bad += not ok
    print("OK      " if ok else "DIFFERS ", name, f"largest difference {gap:.6f}")
sys.exit(bad > 0)
