"""Replay a named finding with the same selected engine and actual external solvers."""
import argparse
import sys

from tests.xval.run_all import main
RECIPES={
    "D01":("analytic","multiplier-charge-domain-ratio-200"),
    "D02":("analytic","ideal-freewheel-two-element-reduced"),
    "D03":("analytic","biased-rc-drop-2pow-32"),
    "D04":("analytic","peak-stroboscopic"),
    "D06":("analytic","grazing-diode-touch"),
    "D07":("analytic","diode-rectangular-recovery"),
    "D08":("analytic","nonlinear-lc-turn-at-knee"),
    "D09":("analytic","grounded-rc-drop-2pow-40"),
    "D10":("analytic","llc-above-np"),
    "W01":("writer","reserved-gate-name"), "W02":("writer","arbitrary-ac-list"),
    "W03":("analytic","nonlinear-lc-turn-at-knee"), "W04":("corpus","fullbridge_rectifier"),
    "W05":("device","diode-rectangular-recovery"), "W06":("corpus","pulse_voltage"),
    "FX":("smallsignal","open-PWM"), "NREF":("analytic","biased-rc-drop-2pow-32"),
    "LIMIT":("analytic","ideal-freewheel-two-element-reduced"),
    "SREF":("corpus","ac_lowpass"), "EDGE":("analytic","grazing-diode-touch"),
    "OPEN":("periodic","psfb-rectifier"),
    "PSFB-RMS":("periodic","psfb-rectifier"),
}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("finding",choices=RECIPES)
    p.add_argument("--case",help="override the example with a case from evidence.csv")
    p.add_argument("--group",help="group for the case override")
    args,other=p.parse_known_args()
    group,case=RECIPES[args.finding]
    sys.argv=[sys.argv[0],"--group",args.group or group,"--case",args.case or case,*other]
    raise SystemExit(main())
