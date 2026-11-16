import shutil
from pathlib import Path
from load_protocols import load_split

out = Path("demo_samples")
out.mkdir(exist_ok=True)
ev = load_split("eval")

real = ev[ev.label == "bonafide"].sample(3, random_state=1)
for i, p in enumerate(real["path"], 1):
    shutil.copy(p, out / f"real_{i}.flac")

for a in ["A09", "A13", "A07", "A17"]:
    row = ev[(ev.label == "spoof") & (ev.attack == a)].sample(1, random_state=1)
    name = f"fake_{a}" + ("_hard" if a == "A17" else "") + ".flac"
    shutil.copy(row["path"].iloc[0], out / name)

print("Saved in", out.resolve())