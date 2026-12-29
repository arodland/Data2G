"""scripts/loss_study.py with paths of 3, 4 and 6 Hz Doppler spread, 3 ms (f3, f4, f6): between MPD (2 Hz) and the 10 Hz
ITU presets. From the worktree's root, under tools/with_native.py, loss_study's arguments."""
import runpy
import sys

from data2g import threads  # noqa: F401  (before numpy: loss_study limits them)

sys.path.insert(0, "scripts")
from data2g import hfchannel as H  # noqa: E402

for d in (3, 4, 6):
    H.ITU_PRESETS[f"f{d}"] = H.FadingPreset(f"f{d}", float(d), 3.0)
sys.argv[0] = "scripts/loss_study.py"
runpy.run_path("scripts/loss_study.py", run_name="__main__")
