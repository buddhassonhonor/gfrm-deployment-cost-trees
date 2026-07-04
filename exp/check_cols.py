import json
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXP_DIR = ROOT / "exp" / "results"

with open(EXP_DIR / "main_results.json") as f:
    rows = json.load(f)

df = pd.DataFrame(rows)
print("Columns:", list(df.columns))
print("Sample row:", df.iloc[0].to_dict())
