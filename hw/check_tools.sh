#!/usr/bin/env bash
# Reports which hardware-flow tools this machine has. Changes nothing.
#   ./hw/check_tools.sh
# Exit status is 0 when everything under "needed now" is present.

VCS_SETUP=/afs/ece.cmu.edu/class/ece240/bin/setup_vcs
YOSYS_AFS=/afs/ece.cmu.edu/usr/mgong2/tools/vtr-verilog-to-routing/build/bin/yosys
INNOVUS_AFS=/afs/ece.cmu.edu/support/cds/share/image/usr/cds/innovus-21.16/bin/innovus
PT_AFS=/afs/ece.cmu.edu/support/synopsys/synopsys.release/T-Foundation/prime/T-2022.03-SP2/bin/pt_shell
SAED=/afs/ece.cmu.edu/support/synopsys/synopsys.release/SAED32_EDK-01312018

missing=0
row()  { printf '  %-8s %-12s %s\n' "$1" "$2" "$3"; }
have() { command -v "$1" 2>/dev/null; }
# need NAME "used for"   -- required; opt NAME "used for" -- optional
need() { local p; p=$(have "$1") && row ok "$1" "$p" || { row MISSING "$1" "$2"; missing=1; }; }
opt()  { local p; p=$(have "$1") && row ok "$1" "$p" || row absent "$1" "$2"; }

echo "host: $(hostname)  ($(sed -n 's/^PRETTY_NAME="\(.*\)"/\1/p' /etc/os-release 2>/dev/null))"

echo "needed now: make test, make test-read, make test-top"
need make "runs every target"
need git  "clone and commit"
if tokens 2>/dev/null | grep -qi 'tokens for ece.cmu.edu'; then row ok "AFS token" "ece.cmu.edu"
else row MISSING "AFS token" "run: kinit && aklog  (VCS and its license sit on AFS)"; missing=1; fi
if p=$(have vcs); then row ok vcs "$p"
elif [ -r "$VCS_SETUP" ]; then row ok vcs "not on PATH yet; 'source setup.sh' adds it from $VCS_SETUP"
else row MISSING vcs "$VCS_SETUP is not readable"; missing=1; fi

echo "tracker: make status, make next, ./pm.py"
need python3 "any Python 3.6 or newer"

echo "optional today"
opt verilator "only make lint-top and make test-verilator"
opt g++       "only Verilator needs it"
if p=$(have yosys); then row ok yosys "$p"
elif [ -x "$YOSYS_AFS" ]; then row ok yosys "$YOSYS_AFS (added by 'source setup.sh')"
else row absent yosys "only make synth"; fi
if p=$(have python3.11 || have python3.12); then row ok "python3.11" "$p"
else row absent "python3.11" "only make vectors and the Python campaigns"; fi

echo "later flow stages, nothing in the repo calls these yet"
opt dc_shell "synthesis to a real library"
if p=$(have innovus); then row ok innovus "$p"
elif [ -x "$INNOVUS_AFS" ]; then row ok innovus "$INNOVUS_AFS (added by 'source setup.sh', licence not checked)"
else row absent innovus "place and route (hw/par)"; fi
if p=$(have pt_shell); then row ok pt_shell "$p"
elif [ -x "$PT_AFS" ]; then row ok pt_shell "$PT_AFS (added by 'source setup.sh', licence not checked)"
else row absent pt_shell "timing and power signoff"; fi
[ -d "$SAED" ] && row ok "SAED32 EDK" "$SAED" || row absent "SAED32 EDK" "gate-level sim and power"

echo
[ "$missing" = 0 ] && echo "ready for the three test suites" || echo "something under 'needed now' is missing"
exit $missing
