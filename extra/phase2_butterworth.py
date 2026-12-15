"""Rounds 9 and 10 again, training only, with Butterworth in place of anisotropic diffusion.
python extra/phase2_butterworth.py r9 trainonly bw ; python extra/phase2_butterworth.py r10 trainonly bw"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase2_trial3 as t3  # noqa: E402
import phase2_grey9 as g9  # noqa: E402

t3.phase1.anisotropic = t3.phase1.butterworth      # top level, so worker processes get it too
g9.BODY_CLOSE, g9.LOW, g9.HIGH = [10], [1], [99.5]  # grey stays as Phase 1 has it
t3.t2.load_set = lambda name: ([dict(s) for s in t3.phase1.load_slices()], [])   # the 44 training slices only

if __name__ == "__main__":
    assert t3.TRAINONLY and t3.phase1.BW_CUTOFF == 90
    t3.main()
