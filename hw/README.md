# Hardware: a protected conv engine test chip

One convolution engine, a weight SRAM, and selectable protection on both the
stored weights and the arithmetic. The chip exists to measure what each
protection costs and what it misses, under injected faults and under a beam.

Direction agreed with Ken Mai, December 2026. Lines marked *proposed* are ours
and not yet confirmed; everything else is implemented or agreed.

Software evidence for every choice below: [../analysis/fp16/](../analysis/fp16/).
Environment setup: [../GETTING_STARTED.md](../GETTING_STARTED.md).
Who is doing what: `make status` (see [Tracking](#tracking)).

## What gets protected

| surface | protection | state |
|---|---|---|
| weight SRAM | mode-selectable: bypass, exponent bound, 2-bit zero-space replica (*proposed*), both, SECDED | bound and SECDED implemented |
| compute path | ABFT checksum lane over an exact wide accumulator, recompute on mismatch (*proposed mechanism*) | agreed in principle, not started |
| input activations | SECDED in the 22-bit word. ABFT does not see a corrupted input | open |
| control | TMR on the bound table; TMR on sequencer and address state (*proposed*) | bound table done |
| selected bit columns | a more robust SRAM cell for the bits that matter | PI suggestion; which bits is open |
| host | SPI today; a rad-hard CPU that loads weights and drives recovery | PI suggestion, open |

Faults come from two sources: the on-chip XOR injector (read path today,
compute path to add) and the beam. Running both on one die gives the ratio
between simulated and real error rates per scheme.

Exponent bit 4 is zero in every conv channel except the fixed DFL projection, so
it is gated on read and needs no hardened cell. Hardened columns are worth spending on the next
exponent bits and the sign.

## Layout

RTL is grouped by component, and a stub sits beside the implemented RTL of the
same block. `rtl/stub.args` lists what is still a stub.

```
hw/
├── rtl/
│   ├── top.v                 pads, S0-S3 pipeline registers
│   ├── check/                sentry_check, secded, bound_table (TMR)
│   ├── readpath/             fault_inject, weight_read_check
│   ├── control/              spi_cfg, ctrl; STUB addrgen, counters
│   └── mac/                  STUB mac_array, actwin, golden
├── model/sram_22b.v          weight macro stand-in, not synthesised
├── verif/src/                testbenches and vector generator
├── verif/data/*.vec          tracked: regenerating needs the checkpoint
├── syn/                      synth.py, synth_results.json (tracked, cited)
├── par/ pwr/                 empty until the flow starts
├── blocks.toml  pm.py        work tracker
├── owners.toml               link to ../owners.toml, who is on which step
└── Makefile
```

## Run

```sh
make test         # bound check, four modes, against the checked-in vectors (VCS)
make test-read    # FP16 read path, ECC faults, bound voting (VCS)
make test-top     # SPI config, bound write, status readback, sequencer (VCS)
make lint-top     # must always pass (needs Verilator)
make stubs        # blocks still stubbed
make synth        # 16 variants -> syn/synth_results.json (Yosys)
make status       # work tracker
```

A stub drives `x` and kills the simulation when clocked out of reset.
`make test-top` passes `+define+STUB_WARN` to downgrade that to a warning; drop
the define once `stub.args` is empty.

## Pipeline

| stage | does |
|---|---|
| S0 | address generate: weight address and bound index |
| S1 | SRAM read; the bound index is registered here |
| S2 | address-gated inject, then SECDED and the bound check in parallel |
| S3 | MAC, accumulate, compare against the golden tile |

- The injector compares the address of the word in flight, so the address is
  pipelined with the data.
- Bound lookup, vote and compare are combinational, so S2 is the critical path.
- `drain` is a single pulse on the cycle the pipeline empties. `PIPE_DEPTH` on
  `ctrl` counts S1, S2, S3 and the accumulator register; err high.
- `VDD_chk`/`VSS_chk` are a separate supply over the checker and bound table,
  so energy per check is measurable. They are pads, not RTL ports.
- Golden is stored once per campaign with injection off; armed passes compare
  against it.

## Weight read path

The 22-bit SRAM word is FP16 in `[15:0]`, five Hamming bits in `[20:16]`, and
overall parity in `[21]`; `secded_encode` builds it. The XOR mask covers all 22
bits and fires only when the read address equals `inject_addr` in the armed
region, so one word per pass is corrupted. SECDED and `sentry_check` both see
that faulted read, which makes SECDED the oracle for scoring the bound check.

- `mac_src` picks what reaches the MACs: bound-checked, raw, or
  SECDED-corrected. The three run over identical cycles.
- `golden_weight` is the SECDED reference; a double error clears
  `golden_valid`.
- `bound_addr` is supplied by `addrgen`, not derived from `weight_addr`,
  because weights per channel (144 for a 16-channel 3x3 slice) is not a power
  of two. Per-channel, per-block and per-layer bounds are the same silicon.
- An unprogrammed bound entry clears `bound_valid` and blocks a defended read.
- `sentry_check` parameters: `MODE` 0 `e <= emax`, 1 adds a floor, 2 signed
  `lo <= w <= hi`, 3 signed plus floor. `REPAIR=1` adds the published
  candidate search. `EXP_W`/`MANT_W` are 5/10 for FP16.

## SPI register map

24-bit frame, MSB first: R/W bit, seven address bits, sixteen data bits. Reads
shift out on MISO in the same frame. Hold the core in reset while loading; only
`start`/`done` cross clock domains.

| addr | reg | fields |
|---|---|---|
| 0x00 | CTRL | `[0]` start (pulse), `[1]` clear counters |
| 0x01 | MODE | `[1:0]` mac_src: 0 sentry, 1 raw, 2 ECC; `[2]` ecc_correct_en |
| 0x02 | INJ_CTRL | `[0]` inject_enable, `[1]` inject_act_region |
| 0x03 | INJ_ADDR | `[11:0]` armed site |
| 0x04 | INJ_MASK_L | mask bits 15:0 |
| 0x05 | INJ_MASK_H | `[5:0]` mask bits 21:16 |
| 0x06 | BND_ADDR | bound table write address |
| 0x07 | BND_DATA | `[4:0]` emax, `[12:8]` emin; the write pulses `bound_wr_en` |
| 0x08 | N_WEIGHTS | weights in one pass |
| 0x09 | N_OC | output channels in the slice |
| 0x0a | CNT_SEL | which counter CNT_LO/HI returns |
| 0x0b | MEM_ADDR | memory pointer, auto-increments per word |
| 0x0c | MEM_DAT_L | word bits 15:0 |
| 0x0d | MEM_DAT_H | `[5:0]` word bits 21:16; the write pulses `mem_wr_en` |
| 0x40 | STATUS (r) | `[0]` busy, `[1]` done (sticky), `[2]` always 1, `[3]` bound_disagreement |
| 0x41 | CNT_LO (r) | selected counter, low half |
| 0x42 | CNT_HI (r) | selected counter, high half |

Below `0x40` is write, `0x40` and above is read. Loading 2,304 weight words is
about 4,600 frames. The SRAM is single-ported, so load while the core is idle.

Not in the map yet: SRAM readback (required for beam runs, to attribute a
mismatch and to count raw upsets), a weights-per-channel stride, `PIPE_DEPTH`,
and the weight-mode and ABFT controls.

## Open decisions

| decision | options | blocks |
|---|---|---|
| lane unroll | 8 output pixels (today: one weight, eight activations) or 8 output channels (eight weights, one activation) | `mac_array`, ABFT, SRAM width |
| loop order | `ic`-outermost (444 B of state) or `oc`-outermost (984 B) | `addrgen`, `actwin` |
| numeric format | *proposed:* FP16 storage, exact fixed-point accumulate, round once | `mac_array`, `golden` |
| accumulator width | *proposed:* about 60 bits per lane, same window for every layer | `mac_array`, `golden` |
| kernel | hardwired 3, or configurable; 1x1 layers are 19% of yolov8n's MACs | `actwin` |
| SRAM row and ECC granularity | per 16-bit weight (37.5% overhead) or per 128-bit row (7.0%) | SRAM macro, SECDED baseline |
| input activation coverage | parity on the buffer, or a carried output checksum | ABFT completeness |
| host | SPI only, or a rad-hard CPU; on the die or on the board | recovery path |
| hardened cell columns | which bits; needs a custom column or a separate small array | SRAM macro |

The lane unroll decides what ABFT covers. With eight output channels per cycle
the checksum weight is computed offline, so the check also catches a corrupted
or misaddressed weight. With eight output pixels the checksum is over the
activations and a wrong weight passes. The channel option also fits the SRAM
better: SAED32 composition gives 232.1 k um^2 for 2304x22 against 215.6 k for
288x176, and an 8-wide bound row is 323 cells against 416 for a single port.

Row ECC moves the published SECDED baseline: overhead drops from 37.5% to 7.0%
and the headline ratio against the bound check from 82x to about 15x. It
corrects one bit per 128 instead of one per 16.

The accumulator proposal comes from `analysis/fp16/acc_width.py`: an exact
accumulator needs 42 to 58 bits across the 64 layers, measured on unfused
weights and 32 images. Rerun on the weights the chip loads.

## Area

Generic gates, Yosys `synth -flatten`. They order variants correctly; absolute
area and timing need the standard-cell flow.

| block (FP16, top defaults) | cells |
|---|---|
| `weight_read_check`, whole read path | 1,496 |
| of which `bound_table`, TMR, DEPTH=16 | 1,115 |
| `spi_cfg` | 433 |
| `ctrl` | 349 |
| `fault_inject` | 124 |
| `sentry_check` | 28 |

`bound_table` is 75% of the read path. `DEPTH=8` is 440 cells, and
`cout % 8 == 0` holds for 99.99% of yolov8n's MACs.

| bound check, detection only | metadata | FP32 | FP16 | FP16 with search |
|---|---|---|---|---|
| exponent 1-sided | 1 B/unit | 46 | **28** | 189 |
| exponent 2-sided | 2 B/unit | 116 | 67 | |
| signed | 8 B/unit | 421 | 209 | 537 |
| signed + floor | 9 B/unit | 491 | 248 | |

The candidate search (`REPAIR=1`) is 85-90% of the block, and the software
result showed the first candidate always wins, so it is dropped.

Yosys' Xilinx LUT mapping is not monotonic at this scale; `synth.py` records
both, trust the gates.

## Verification

| suite | covers |
|---|---|
| `make test` | 7,680 vectors, 0 mismatches: 1,920 per bound mode, real yolov8n weights and bounds, generated from `weightSentry.Bounds` itself |
| `make test-read` | read path, TMR vote under a forced bank, address and region gating, all 22 single-bit and 924 double-bit patterns against SECDED |
| `make test-top` | SPI, bound write, status readback, sequencer |

Gaps: the equivalence vectors are FP32 while the chip is FP16; only `flag` is
compared, so `REPAIR=1` has no equivalence proof; the TMR vote is one-ninth
covered; there is no bit-accurate model of the datapath yet, and `golden`
needs one.

## Tracking

`blocks.toml` holds the work as tracks. A track is a path, such as datapath
protection or the host, and its steps run in order: research, then the
decision, then the hardware. The research log is in the same file, as
`[[log]]` entries at the end; an entry with `step = "track.step"` shows on
that card. `pm.py` reads it.

Who is on each step is in [owners.toml](../owners.toml) at the repo root (linked here as `hw/owners.toml`), one line per step. To
take a step, put your name between its quotes and commit to `main`;
[GitHub's editor](https://github.com/mg-04/yolov8-project/edit/main/owners.toml)
does it without a clone.

```sh
make status                          # every track
make next                            # steps in progress or ready to start
./pm.py next --owner aditi
./pm.py set inject.counters status doing
./pm.py set inject.counters owner ananya   # writes owners.toml
make owners                          # after adding, removing or renaming steps
./pm.py check                        # bad references, cycles, disagreement with stub.args
./pm.py md                           # markdown table for an email or a page
make pull                            # fold status changes made on the page into blocks.toml
make site                            # optional: refresh the page's fallback copy
```

The project page reads `blocks.toml` and `owners.toml` from `main` of this
repo on GitHub each time it loads, so pushing here updates it; GitHub caches the file for about
five minutes. A local Jekyll build of the site reads the checkout beside it
instead (`../yolov8-project`, or `TRACKER_TOML=path`) and rebuilds when
either file changes. `make site` only refreshes `_data/radhard_cnn/tasks.json` in the
site checkout (`SITE=` overrides the path), which the page shows when GitHub
cannot be reached.

Statuses are `todo`, `doing`, `review`, `done`. A step waits on the one before
it in its track, plus anything in its `needs`; that is computed, never stored.
