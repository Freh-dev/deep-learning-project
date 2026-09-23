import json
from pathlib import Path

here = Path.cwd()
print("looking in", here)

# find any json files lying around
files = list(here.rglob("*.json"))
print(f"\n{len(files)} json files")

for f in files:
    print(" ", f.relative_to(here), f.stat().st_size // 1024, "KB")


# check the usual suspects
print("\nlooking for the data file...")
for name in ["scenarios.json", "qa_pairs.json", "benchmark.json"]:
    found = list(here.rglob(name))
    if found:
        print("found", found[0].relative_to(here))
    else:
        print("no", name)


# peek inside scenarios.json
cands = list(here.rglob("scenarios.json"))
if cands:
    path = cands[0]
    print("\nopening", path.relative_to(here))

    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    print("type:", type(data).__name__)

    if isinstance(data, dict):
        print("keys:", list(data.keys()))
        # assume the actual rows are under "data"
        rows = data.get("data", [])
        print("rows:", len(rows))
        if rows:
            first = rows[0]
            print("fields:", list(first.keys()))
            for k, v in first.items():
                s = str(v)
                print(f"  {k}: {s[:80]}{'...' if len(s) > 80 else ''}")

    elif isinstance(data, list):
        print("items:", len(data))
        if data:
            print("fields:", list(data[0].keys()))