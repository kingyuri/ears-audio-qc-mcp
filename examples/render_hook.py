"""Example: run EARS after every render in your own pipeline, and act on the status."""
import subprocess
import sys
from pathlib import Path

master = Path(sys.argv[1])            # e.g. D:/Shorts/ep12/final.mp4
script = master.with_name("script.txt")

r = subprocess.run(["ears", "analyze", str(master), "--profile", "narrated",
                    *(["--script", str(script)] if script.exists() else [])])
status = (master.parent / f"{master.stem}_ears" / "status.txt").read_text().strip()

if status == "AUTO_FIX":
    subprocess.run(["ears", "fix", str(master.parent / f"{master.stem}_ears")])
    print("Fixed copy written to the fixes/ folder. Re-check it and listen before replacing the master.")
elif status in ("HUMAN_REVIEW", "HOLD"):
    print(f"{status}: read {master.stem}_ears/review_summary.md before publishing.")
else:
    print("PASS")
