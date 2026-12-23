from pathlib import Path
import json
import ast
import pandas as pd

ROOT = Path(__file__).resolve().parent
manifest = json.loads((ROOT / "results_manifest.json").read_text(encoding="utf-8"))
checks = []

def check(label, condition, detail=""):
    status = "PASS" if condition else "FAIL"
    checks.append(condition)
    print(f"{status}: {label}" + (f" — {detail}" if detail else ""))

book_pages = list((ROOT / "raw").glob("A*.jpg")) + list((ROOT / "raw").glob("B*.jpg"))
camera_names = ["boston_cooking_a.jpg", "boston_cooking_b.jpg", "linguistics_thesis_a.jpg", "linguistics_thesis_b.jpg"]
camera_files = [ROOT / "raw" / name for name in camera_names]
check("103 scanned book pages", len(book_pages) == 103, str(len(book_pages)))
check("4 supplementary camera photos", all(p.is_file() for p in camera_files), str(sum(p.is_file() for p in camera_files)))
check("107 primary OCR sources", len(book_pages) + sum(p.is_file() for p in camera_files) == 107)
check("107 enhanced images", len(list((ROOT / "enhanced").glob("*.png"))) == 107)
check("107 raw OCR text files", len(list((ROOT / "results").glob("*_raw.txt"))) == 107)
check("107 enhanced OCR text files", len(list((ROOT / "results").glob("*_final.txt"))) == 107)
check("24 verified references", len(list((ROOT / "references").glob("*.txt"))) == 24)
check("5 DIBCO input pages", len(list((ROOT / "DIBCO2009").glob("*.bmp"))) == 5)
check("5 DIBCO ground-truth masks", len(list((ROOT / "DIBCO2009").glob("*.tiff"))) == 5)
check("12 synthetic degradation examples", len(pd.read_csv(ROOT / "degradation_examples" / "manifest.csv")) == 12)
smartdoc = pd.read_csv(ROOT / "smartdoc_examples" / "manifest.csv")
check("3 SmartDoc original frames", len(smartdoc) == 3 and all((ROOT / "smartdoc_examples" / p).is_file() for p in smartdoc.original_file))
check("3 SmartDoc rectified frames", len(smartdoc) == 3 and all((ROOT / "smartdoc_examples" / p).is_file() for p in smartdoc.rectified_file))

expected_rows = {"scores.csv": 103, "raw/camera.csv": 4, "errors.csv": 24, "raw/light.csv": 24}
for rel, expected in expected_rows.items():
    path = ROOT / rel
    if path.is_file():
        frame = pd.read_csv(path)
        check(f"{rel} row count", len(frame) == expected, f"{len(frame)} / {expected}")
    else:
        check(f"{rel} exists", False)

scores = pd.read_csv(ROOT / "scores.csv")
camera = pd.read_csv(ROOT / "raw" / "camera.csv")
errors = pd.read_csv(ROOT / "errors.csv")
light = pd.read_csv(ROOT / "raw" / "light.csv")
actual = {}
for unit in ["char", "word"]:
    total = errors[unit + "s"].sum()
    actual[f"{unit}_raw"] = errors[f"raw_{unit}_edits"].sum() / total
    actual[f"{unit}_full"] = errors[f"final_{unit}_edits"].sum() / total
    actual[f"{unit}_light"] = light[f"{unit}_edits"].sum() / total
for key, value in actual.items():
    expected = manifest["metrics"][key]
    check(f"metric {key}", abs(float(value) - float(expected)) <= 0.00005, f"{value:.5%} vs {expected:.5%}")

# Check the Streamlit source syntax without requiring Streamlit to be installed in the validator environment.
try:
    ast.parse((ROOT / "app.py").read_text(encoding="utf-8"))
    check("app.py syntax", True)
except SyntaxError as exc:
    check("app.py syntax", False, str(exc))

# Check notebook JSON and that the three SmartDoc samples are listed for the app.
try:
    nb = json.loads((ROOT / "PageLab.ipynb").read_text(encoding="utf-8"))
    check("notebook JSON", isinstance(nb.get("cells"), list) and len(nb["cells"]) >= 60)
except Exception as exc:
    check("notebook JSON", False, str(exc))

samples = pd.read_csv(ROOT / "raw" / "samples.csv")
smartdoc_paths = set(samples.file.astype(str))
check("SmartDoc sample picker entries", all(f"smartdoc_examples/{p}" in smartdoc_paths for p in smartdoc.original_file))

print("\nFINAL PROJECT VALIDATION:", "PASS" if all(checks) else "FAIL")
raise SystemExit(0 if all(checks) else 1)
