"""Step A of evaluation_results_refiner_masks/PREDECLARATION.md: existing vs mask-consistent refiner on validation.

Reads the per-slice files written by evaluate_refiner_masks.py
  per_slice_oofavg.csv      existing averaged refiner (trained with true masks)      methods base, oofavg@true/estimated
  per_slice_oofestavg.csv   mask-consistent averaged refiner (trained with estimated) methods base, oofestavg@true/estimated
and reports, per region and pixel class, the pooled RMSE change vs base (HU) with slice-bootstrap intervals and the
paired difference new@estimated - old@estimated (primary endpoint: body, artifact pixels).
Output: evaluation_results_refiner_masks/stepA_summary.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "evaluation_results_refiner_masks"
PARTS = ["artifact", "d0-5", "d5-10", "d10-20", "d20-40"]
COLS = ["oofavg@true", "oofavg@estimated", "oofestavg@true", "oofestavg@estimated"]


def main():
    a, b = pd.read_csv(OUT / "per_slice_oofavg.csv"), pd.read_csv(OUT / "per_slice_oofestavg.csv")
    key = ["region", "id", "part"]
    ba, bb = (x[x.method == "base"].set_index(key).sort_index() for x in (a, b))
    if not (ba.index.equals(bb.index) and np.allclose(ba.sse, bb.sse, rtol=1e-6) and (ba.n == bb.n).all()):
        raise SystemExit("the two runs do not share the same base predictions / slices")
    d = pd.concat([a, b[b.method != "base"]])
    rng = np.random.default_rng(0)
    rows = []
    for region in ("body", "head"):
        for part in PARTS:
            s = d[(d.region == region) & (d.part == part)]
            ps = s.pivot_table(index="id", columns="method", values="sse")
            pn = s.pivot_table(index="id", columns="method", values="n")
            rm = lambda c, ix=slice(None): np.sqrt(ps[c].values[ix].sum() / max(pn[c].values[ix].sum(), 1))
            idx = rng.integers(0, len(ps), (2000, len(ps)))
            rec = dict(region=region, part=part, n_slices=len(ps), base=rm("base"))
            boot = {c: np.array([rm(c, ix) - rm("base", ix) for ix in idx]) for c in COLS}
            for c in COLS:
                rec[c] = rm(c) - rm("base")
                rec[c + "_lo"], rec[c + "_hi"] = np.percentile(boot[c], [2.5, 97.5])
            diff = boot["oofestavg@estimated"] - boot["oofavg@estimated"]
            rec["new_minus_old@estimated"] = rec["oofestavg@estimated"] - rec["oofavg@estimated"]
            rec["diff_lo"], rec["diff_hi"] = np.percentile(diff, [2.5, 97.5])
            rec["recovered_frac"] = rec["oofestavg@estimated"] / rec["oofavg@true"] if rec["oofavg@true"] else np.nan
            rows.append(rec)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "stepA_summary.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 250)
    show = ["region", "part", "base"] + COLS + ["new_minus_old@estimated", "diff_lo", "diff_hi", "recovered_frac"]
    print("change vs base (HU); negative = better")
    print(df[show].round(2).to_string(index=False))
    p = df[(df.region == "body") & (df.part == "artifact")].iloc[0]
    print(f"\nPRIMARY (body, artifact pixels): new@estimated - old@estimated = {p['new_minus_old@estimated']:+.2f} HU "
          f"[{p.diff_lo:+.2f}, {p.diff_hi:+.2f}] -> {'RECOVERED' if p.diff_hi < 0 else 'NOT recovered'} "
          f"(interval {'below' if p.diff_hi < 0 else 'not below'} 0)")
    for c in COLS:
        print(f"  {c:<22} {p[c]:+.2f} [{p[c + '_lo']:+.2f}, {p[c + '_hi']:+.2f}]")


if __name__ == "__main__":
    main()
