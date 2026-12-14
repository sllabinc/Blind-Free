"""Run every reproduction script and figure script in order; output goes to results/ and figures/out/.
Usage: python reproduce/run_all.py [repository root]
"""
import os, sys, subprocess
ROOT = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
STEPS = ['reproduce/table_A1.py', 'reproduce/section5.py', 'reproduce/gaps.py', 'reproduce/servo_error.py',
         'reproduce/kinematic_virtual1.py', 'reproduce/images.py', 'reproduce/snr.py', 'reproduce/d1.py',
         'reproduce/ch6.py', 'reproduce/servo_1m.py', 'reproduce/analytic.py', 'reproduce/additional_values.py',
         'figures/fig02_05_07_skypaths.py', 'figures/fig03_12_onsky1.py', 'figures/fig04_p13_frames.py',
         'figures/fig06_zenith_pass.py', 'figures/fig08_snr_altitude.py', 'figures/fig09_d1_examples.py',
         'figures/fig10_d1_trail_snr.py', 'figures/fig11_interruption.py']
failed = []
for s in STEPS:
    print(f'\n===== {s} =====', flush=True)
    r = subprocess.run([sys.executable, os.path.join(ROOT, s), ROOT])
    if r.returncode: failed.append(s)
print('\nfailed:', failed if failed else 'none')
