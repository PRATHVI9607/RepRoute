"""Draw the current (non-stale) analysis figures with kai.analysis.plots for the KAI_WORK dataset.

E4 (phase diagram) and E7 (sim-to-real) are left out while their summaries are stale.
Usage: [KAI_WORK=transfer/<x>] python scripts/shots/analysis_figs.py <tag>
"""

import shutil
import sys
from pathlib import Path

from kai.analysis import plots

tag = sys.argv[1]
plots.style()
for fn in (
    plots.fig_pareto, plots.fig_certificate, plots.fig_costs, plots.fig_ablations,
    plots.fig_overhead,
):  # fmt: skip
    try:
        p = fn()
    except (FileNotFoundError, KeyError) as e:
        print(f"skip {fn.__name__}: {e!r}")
        continue
    dst = Path("docs/screenshots") / f"analysis_{tag}_{p.stem}.png"
    shutil.copy(p, dst)
    print(dst)
