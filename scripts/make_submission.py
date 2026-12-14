"""Write the Codabench Track 2 submission: a ZIP holding only prediction.jsonl.

Each line: {"file_id", "label": "real" | "fake", "explanation": <plain text>}. The explanation is the fixed E1b text of
the predicted class (system/class_texts.json). Plain text without XML tags, because the official scorer compares the
submitted text as is with tag-free reference Evidence text.

  python scripts/make_submission.py      -> work/submission/prediction.jsonl, work/submission/submission.zip
"""
import argparse
import json
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

ap = argparse.ArgumentParser()
ap.add_argument("--fused", default="work/fused_eval.csv")
ap.add_argument("--texts", default="system/class_texts.json")
ap.add_argument("--ids", default="data/manifests/eval.csv", help="full evaluation list (row order of the output)")
ap.add_argument("--out", default="work/submission")
a = ap.parse_args()

ids = pd.read_csv(ROOT / a.ids).file_id.tolist()
dec = pd.read_csv(ROOT / a.fused).set_index("file_id").label.to_dict()
texts = json.loads((ROOT / a.texts).read_text())
assert len(set(ids)) == len(ids), "duplicate ids"
missing = [i for i in ids if i not in dec]
assert not missing, f"{len(missing)} ids lack a decision, e.g. {missing[:3]}"
assert set(dec[i] for i in ids) <= {"real", "fake"}

out = ROOT / a.out
out.mkdir(parents=True, exist_ok=True)
with open(out / "prediction.jsonl", "w", encoding="utf-8", newline="\n") as f:
    for i in ids:
        f.write(json.dumps({"file_id": i, "label": dec[i], "explanation": texts[dec[i]]}, ensure_ascii=False) + "\n")
# deterministic zip (fixed timestamp and permissions): the same predictions always give the same sha256
zi = zipfile.ZipInfo("prediction.jsonl", date_time=(2026, 1, 1, 0, 0, 0))
zi.compress_type, zi.external_attr = zipfile.ZIP_DEFLATED, 0o644 << 16
with zipfile.ZipFile(out / "submission.zip", "w") as z:
    z.writestr(zi, (out / "prediction.jsonl").read_bytes())
lab = pd.Series([dec[i] for i in ids]).value_counts().to_dict()
print(f"{len(ids)} rows, labels {lab} -> {out / 'submission.zip'}")
