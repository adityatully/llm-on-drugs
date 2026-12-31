"""How far each drug's change has come at each layer, from the saved change maps of step 1. CPU only, no model.

Usage: python scripts/spread.py DATA_FOLDER OUTPUT_FILE
change[t, l, k] = norm(out[drugged] - out[shadow]) / typical_norm[l, k]: both rows read the same words.
Per drug and layer: mean over the 32 heads, and the MLP, averaged over tokens inside an answer, then over the 10 questions.
It shows where the change ARRIVES. It does not show which part matters: only a repair (cut) can show that.
"""
import json, sys
from pathlib import Path
import torch

data, out = Path(sys.argv[1]), Path(sys.argv[2])
rows = {}
for dose in (0.4, 0.8):
    sums = {}
    for q in range(1, 11):
        maps = torch.load(data / f"step1/q{q:02d}_dose{round(dose * 100):03d}.pt", map_location="cpu", weights_only=True)
        for drug, m in maps.items(): sums.setdefault(drug, []).append(m["change"].float().mean(0))  # [36, 33]
    for drug, answers in sums.items():
        m = torch.stack(answers)  # [10, 36, 33]
        rows[f"{drug} {dose}"] = {"heads": m[..., :32].mean((0, 2)).tolist(), "mlp": m[..., 32].mean(0).tolist(),
                                  "head_spread_over_questions": m[..., :32].mean(2).std(0).tolist()}
out.write_text(json.dumps(rows))
for name, r in rows.items():
    print(f"{name:18}", "heads", " ".join(f"{v:5.2f}" for v in r["heads"][::3]), "| mlp", " ".join(f"{v:5.2f}" for v in r["mlp"][::3]))
