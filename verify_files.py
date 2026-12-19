"""Check package file contents with the Python standard library."""
from hashlib import sha256
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
rows=(ROOT/"SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
problems=[]
for row in rows:
    digest,name=row.split("  ",1)
    f=(ROOT/name).resolve()
    if not f.is_relative_to(ROOT) or not f.is_file() or sha256(f.read_bytes()).hexdigest()!=digest:
        problems.append(name)
print(f"Verified {len(rows)-len(problems)} of {len(rows)} files.")
for name in problems:
    print("Missing or different:",name)
sys.exit(int(bool(problems)))
