"""python3 tools/build_webapp.py <out_dir_with_model.json_and_results.json> -> webapp/index.html (single self-contained file)."""
import json, sys, pathlib
root = pathlib.Path(__file__).resolve().parent.parent
out = pathlib.Path(sys.argv[1])
model = json.loads((out / "model.json").read_text())
results = json.loads((out / "results.json").read_text())
keep = {k: results[k] for k in ("base_rate", "cost", "scenario", "synthetic", "n", "results", "ci_logreg_vs_age", "spotlight")}
html = (root / "webapp" / "template.html").read_text()
html = html.replace("/*SCORE_JS*/", (root / "webapp" / "score.js").read_text())
html = html.replace("/*MODEL_JSON*/null", json.dumps(model, separators=(",", ":")))
html = html.replace("/*RESULTS_JSON*/null", json.dumps(keep, separators=(",", ":")))
if model.get("synthetic"):
    html = html.replace("<title>", "<title>[DEV BUILD, SYNTHETIC MODEL] ")
(root / "webapp" / "index.html").write_text(html)
print("wrote webapp/index.html", len(html) // 1024, "KB")
