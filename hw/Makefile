# Equivalence check: the Verilog comparator against the Python that produced
# every number in this project. `make test` runs all four bound modes.
#
# Stage layout follows ece725/digital/gcd: rtl/ verif/ syn/ par/ pwr/, each
# stage with src/ for inputs and a gitignored run directory for tool output.
# verif/rtl is the RTL-netlist run dir; verif/syn and verif/par are where the
# same vectors run against the synthesised and placed netlists once a
# gate-level simulator is available.
#
# Every test runs under VCS. `source setup.sh` puts vcs on PATH via the ece240
# script, which picks the release matching the OS; the fallback below is
# RHEL 8 only. Verilator is optional: `make test-verilator` runs the same
# vectors through the C++ harness, and `make lint-top` lints with it.
VERILATOR ?= verilator
VCS ?= $(shell command -v vcs 2>/dev/null || \
         echo /afs/ece.cmu.edu/support/synopsys/synopsys.release/T-Foundation/vcs/T-2022.06/bin/vcs)
RTL       := rtl/check/sentry_check.v
TB        := verif/src/tb_sentry_check.sv
TB_CPP    := verif/src/tb_sentry_check.cpp
DATA      := verif/data
BUILD     := verif/rtl
READ_RTL  := $(RTL) rtl/check/secded.v rtl/check/bound_table.v \
             rtl/readpath/fault_inject.v rtl/readpath/weight_read_check.v
READ_TB   := verif/src/tb_weight_read_check.sv

MODES     := exp1 exp2 sgn sgnf
MODE_exp1 := 0
MODE_exp2 := 1
MODE_sgn  := 2
MODE_sgnf := 3

# 8/23 is FP32, 5/10 is FP16. The checked-in vectors are FP32.
EXP_W  ?= 8
MANT_W ?= 23
REPAIR ?= 0

.PHONY: test test-verilator test-read vectors synth clean
.PRECIOUS: $(BUILD)/%/simv $(BUILD)/%/sim

test: $(addprefix run-,$(MODES))
test-verilator: $(addprefix vrun-,$(MODES))

test-read: $(BUILD)/read/simv
	@cd $(BUILD)/read && ./simv -q

$(BUILD)/read/simv: $(READ_RTL) $(READ_TB)
	@mkdir -p $(BUILD)/read
	@cd $(BUILD)/read && $(VCS) -sverilog -full64 -q -top tb_weight_read_check \
	  -o simv $(addprefix $(abspath .)/,$(READ_RTL) $(READ_TB))

run-%: $(BUILD)/%/simv
	@printf '%-6s ' $*
	@cd $(BUILD)/$* && ./simv -q +vec=$(abspath $(DATA)/$*.vec) | tee run.log
	@grep -q 'mismatches  OK$$' $(BUILD)/$*/run.log   # simv exits 0 even after $$fatal

$(BUILD)/%/simv: $(RTL) $(TB)
	@mkdir -p $(BUILD)/$*
	@cd $(BUILD)/$* && $(VCS) -sverilog -full64 -q -top tb_sentry_check -o simv \
	  -pvalue+tb_sentry_check.MODE=$(MODE_$*) -pvalue+tb_sentry_check.EXP_W=$(EXP_W) \
	  -pvalue+tb_sentry_check.MANT_W=$(MANT_W) -pvalue+tb_sentry_check.REPAIR=$(REPAIR) \
	  $(addprefix $(abspath .)/,$(RTL) $(TB)) > compile.log 2>&1 || { cat compile.log; exit 1; }

# Verilator 4.028 has no --build, so the generated makefile is invoked
# directly, and --exe needs an absolute path to the harness.
vrun-%: $(BUILD)/%/sim
	@printf '%-6s ' $*
	@./$< $(DATA)/$*.vec

$(BUILD)/%/sim: $(RTL) $(TB_CPP)
	@mkdir -p $(BUILD)/$*
	@$(VERILATOR) --cc $(RTL) --exe $(abspath $(TB_CPP)) --top-module sentry_check \
	  -GMODE=$(MODE_$*) -GEXP_W=$(EXP_W) -GMANT_W=$(MANT_W) -GREPAIR=$(REPAIR) \
	  --Mdir $(BUILD)/$* -o sim -Wno-fatal
	@$(MAKE) -s -C $(BUILD)/$* -f Vsentry_check.mk sim

vectors:
	./verif/src/gen_vectors.py

synth:
	./syn/src/synth.py --json syn/synth_results.json

clean:
	rm -rf $(BUILD) verif/syn verif/par syn/WORK/* par/src/WORK pwr/WORK

# --- chip top -------------------------------------------------------------
# The top is real at the boundary and stubbed inside. This target must always
# pass: a change that breaks it does not merge. UNUSED and DECLFILENAME are
# waived because a stub legitimately ignores its ports; CMPCONST is waived
# because the bound-table range check folds away at a power-of-two DEPTH.
RTL_ALL := $(shell grep -hv '^\#' rtl/rtl.args rtl/stub.args model/model.args)
LINTWAIVE := -Wno-UNUSED -Wno-DECLFILENAME -Wno-CMPCONST

.PHONY: lint-top test-top stubs
lint-top:
	@$(VERILATOR) --lint-only -Wall $(LINTWAIVE) -Irtl --top-module top $(RTL_ALL)
	@echo "lint-top OK  ($(words $(shell grep -hv '^\#' rtl/stub.args)) stubs remaining)"

stubs:
	@echo "stubs remaining:"
	@grep -hv '^\#' rtl/stub.args | sed 's/^/  /'

test-top: $(BUILD)/top/simv
	@cd $(BUILD)/top && ./simv -q

$(BUILD)/top/simv: $(RTL_ALL) verif/src/tb_top.sv rtl/stub_guard.vh Makefile
	@mkdir -p $(BUILD)/top
	@cd $(BUILD)/top && $(VCS) -sverilog -full64 -q -top tb_top -o simv \
	  +define+STUB_WARN +incdir+$(abspath rtl) \
	  $(addprefix $(abspath .)/,$(RTL_ALL) verif/src/tb_top.sv)

# STUB_WARN is here only while the datapath is stubbed: it downgrades the
# stub guard from fatal to a warning so the sequencer can be seen to complete.
# Drop the define once the last file leaves rtl/stub.args, and a stubbed path
# becomes a hard failure again.

# --- work tracker ---------------------------------------------------------
.PHONY: status next
status:
	@./pm.py
next:
	@./pm.py next

# The project page reads blocks.toml from GitHub; `site` only refreshes its fallback copy.
SITE ?= /home/mgong2/tools/mg-04.github.io
STATE ?= https://raw.githubusercontent.com/mg-04/mg-04.github.io/pm-state/radhard-cnn.json
.PHONY: site pull owners
# Fold status changes made on the page back into blocks.toml.
pull:
	@./pm.py pull $(STATE)

# Rebuild owners.toml after adding, removing or renaming steps; names are kept.
owners:
	@./pm.py owners

site:
	@./pm.py check
	@./pm.py json > $(SITE)/_data/radhard_cnn/tasks.json
	@echo "wrote $(SITE)/_data/radhard_cnn/tasks.json"
