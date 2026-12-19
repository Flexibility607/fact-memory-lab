"""Rebuild from source data or audit the saved numbers. No downloads."""
from pathlib import Path
import argparse
import os
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
sys.path.insert(0,str(SRC))
sys.dont_write_bytecode=True
os.environ["PYTHONDONTWRITEBYTECODE"]="1"


def main():
    p=argparse.ArgumentParser()
    p.add_argument("action", choices=("all","audit","smoke","paper","web","controls"), nargs="?",default="audit")
    p.add_argument("--jobs",type=int,default=3,help="independent CPU workers")
    p.add_argument("--out",type=Path,default=ROOT/"rebuilt",help="new directory for outputs")
    args=p.parse_args()
    out=args.out.expanduser().resolve()
    if out in ((ROOT/"results").resolve(), (ROOT/"validation").resolve()):
        p.error("Keep the archived results. Choose a new --out directory.")
    if args.jobs<1:
        p.error("--jobs must be positive")
    out.mkdir(parents=True,exist_ok=True)
    if args.action=="web":
        from build_web import build
        build(ROOT/"results",out/"index.html")
        return
    if args.action=="controls":
        for rel,params in (("src/finite_code.py",["--jobs",str(args.jobs)]),("tests/shift_control.py",[])):
            subprocess.run([sys.executable, "-u", str(ROOT/rel), *params,"--out",str(out)],cwd=ROOT,check=True)
        names=["codec_lengths.csv","codec_trials.csv","codec_summary.csv","template_shift.csv"]
        modified=[n for n in names if (ROOT/"validation"/n).read_bytes()!=(out/n).read_bytes()]
        print("Changed control files:",modified or "none")
        return
    import theory
    theory.run(out)
    if args.action=="paper":
        return
    def do(script,*params):
        subprocess.run([sys.executable,"-u",str(SRC/script),*params,"--out",str(out),
                       "--jobs",str(args.jobs)],cwd=ROOT,check=True)
    if args.action=="smoke":
        do("train.py","--suite","smoke")
        import csv
        def read(p):
            with p.open(encoding="utf-8") as f:
                return list(csv.DictReader(f))
        checkpoint=read(out/"smoke.csv")
        saved=read(ROOT/"results"/"mlp.csv")
        chosen=[r for r in saved if r["step"]=="500" and r["seed"]=="3407" and r["width"] in ("16","96")]
        print("Exact agreement with stored six fits:",checkpoint==chosen)
        return
    if args.action=="all":
        do("load_sweep.py")
        for suite in ("mlp","att","folds","verify"):
            do("train.py","--suite",suite)
    else:
        for name in ("load","mlp","att","folds","verify"):
            shutil.copyfile(ROOT/"results"/(name+".csv"),out/(name+".csv"))
    from identify import run as identify
    from analyze import run as analyze
    from build_web import build
    identify(out)
    analyze(out)
    build(out,out/"index.html")
    changed=[]
    for f in sorted((ROOT/"results").glob("*")):
        if f.suffix not in (".csv",".json"):
            continue
        dest=out/f.name
        if not dest.exists() or f.read_text(encoding="utf-8")!=dest.read_text(encoding="utf-8"):
            changed.append(f.name)
    print("Changed results relative to archive:",changed or "none")
    if changed:
        print("Hardware or runtime differences may affect training. Inspect changed rows.")
    print("Page:",out/"index.html")


if __name__=="__main__":
    main()
