"""Write docs/assets/results.js (the page's results table) from the evaluation summaries.

    python tools/make_results_js.py RUN_2TB/summary.json [RUN_4TB/summary.json]
Each summary holds test metrics for v3 ("v3") and the run's model ("v5_2tb").
"""
import json
import sys
from pathlib import Path

ROWS = [("Hidden-surface F-score ↑", "f_hid", 3, False), ("Visible-surface F-score ↑", "f_vis", 3, False),
        ("Whole-cloud F-score ↑", "f_all", 3, False), ("Chamfer distance ↓", "cd_all", 3, True),
        ("Side-view coverage (90°) ↑", "cov_90", 3, False), ("Object thickness error ↓", "extent_abs_err", 3, True),
        ("Front depth error ↓", "front_mae", 3, True), ("Colour error (0–255) ↓", "rgb_err", 2, True)]


def mean(S, model, key):
    v = S["test"]["all"]["models"][model][key]
    return round(v["mean"] if isinstance(v, dict) else v, 4)


S = [json.loads(Path(p).read_text()) for p in sys.argv[1:]]
rows = []
for name, k, dp, lower in ROWS:
    vals = [mean(S[0], "v3", k), mean(S[0], "v5_2tb", k), mean(S[1], "v5_2tb", k) if len(S) > 1 else None]
    rows.append({"name": name, "v": vals, "dp": dp, "lower": lower})
out = {"rows": rows, "frames": "4 M" if len(S) > 1 else "2 M",
       "note": "512 test scenes, 1–3 objects each. Thickness error = |predicted ÷ true front-to-back extent − 1| per object. "
               "Side-view coverage = share of the true silhouette covered when the cloud is viewed from 90° to the side."}
dst = Path(__file__).resolve().parents[1] / "docs/assets/results.js"
dst.write_text("window.RESULTS = " + json.dumps(out, ensure_ascii=False) + ";\n")
print(json.dumps(rows, ensure_ascii=False, indent=0))
