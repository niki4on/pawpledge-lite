"""python3 tools/make_parity_cases.py model.json out.json : random synthetic profiles scored by the Python scorer (no competition data)."""
import json, math, random, sys
random.seed(5)
spec = json.load(open(sys.argv[1]))
CAT_FIELDS = ["Type", "Gender", "MaturitySize", "FurLength", "Vaccinated", "Dewormed", "Sterilized", "Health", "Breed1"]

def raw_numeric(row):
    words = len(str(row.get("Description") or "").split())
    b2, b1, fee = int(row.get("Breed2") or 0), int(row.get("Breed1") or 0), float(row.get("Fee") or 0)
    return {"age_log": math.log1p(min(float(row.get("Age") or 0), 120)), "qty_log": math.log1p(min(float(row.get("Quantity") or 1), 10)),
            "fee_pos": 1.0 if fee > 0 else 0.0, "fee_log": math.log1p(min(fee, 1000)), "video": float(min(float(row.get("VideoAmt") or 0), 3)),
            "photo": float(min(float(row.get("PhotoAmt") or 0), 10)), "words_log": math.log1p(min(words, 300)), "mixed": 1.0 if (b2 > 0 or b1 == 307) else 0.0}

def score_row(spec, row):
    raw = raw_numeric(row); z = spec["intercept"]; i = 0
    for k in spec["numeric"]:
        z += spec["coef"][i] * (raw[k] - spec["mean"][k]) / spec["std"][k]; i += 1
    for f in CAT_FIELDS:
        v = int(row.get(f) or 0)
        for l in spec["levels"][f]:
            z += spec["coef"][i] * (1.0 if v == l else 0.0); i += 1
    if int(row.get("Breed1") or 0) not in spec["levels"]["Breed1"]:
        z += spec["coef"][i]
    return 1 / (1 + math.exp(-z))

cases = []
for _ in range(60):
    r = {"Type": random.choice([1, 2]), "Age": random.randint(0, 150), "Gender": random.choice([1, 2, 3]), "MaturitySize": random.choice([1, 2, 3, 4]),
         "FurLength": random.choice([1, 2, 3]), "Health": random.choice([1, 2, 3]), "Vaccinated": random.choice([1, 2, 3]), "Dewormed": random.choice([1, 2, 3]),
         "Sterilized": random.choice([1, 2, 3]), "PhotoAmt": random.randint(0, 12), "VideoAmt": random.randint(0, 4), "Fee": random.choice([0, 0, 50, 300, 2000]),
         "Quantity": random.randint(1, 12), "Breed1": random.choice([307, 266, 265, 999, 0, 20, 141]), "Breed2": random.choice([0, 0, 307, 5]),
         "Description": "w " * random.randint(0, 400)}
    cases.append({"row": r, "p": score_row(spec, r)})
json.dump(cases, open(sys.argv[2], "w"))
