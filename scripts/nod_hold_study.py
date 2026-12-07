"""#403: scripts/loss_study.py with nods held after a lost one, or not, and
with #401's detector or the fragile one before it (coherent score alone, THR
37.0), so the hold is judged where nods are lost too.

    DATA2G_PEP_REF_DB=5 python -m scripts.nod_hold_study --hold on --detector fragile -- --out x.csv ...

Everything after `--` goes to loss_study. Pool workers fork after the patch.
"""

from data2g import threads  # noqa: E402

threads.limit(1)

import argparse  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402

from data2g.arq import link, nod  # noqa: E402
from scripts import loss_study  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hold", choices=("on", "off"), required=True)
    ap.add_argument("--detector", choices=("fixed", "fragile"), required=True)
    a, rest = ap.parse_known_args()
    if a.hold == "off":
        link.NOD_HOLD_MAX = 0  # hold 0 bursts: nods resume at once
    if a.detector == "fragile":
        nod.THR, nod.SQ_THR = 37.0, np.inf
    sys.argv = ["loss_study", *[x for x in rest if x != "--"]]
    loss_study.main()


if __name__ == "__main__":
    main()
