# Hardware Fault Injection in YOLOv8

Measuring how single-bit hardware errors affect object detection, and building the
cheapest defence that covers the dominant failure mode. The software campaigns are
complete; current work is the RTL for a radiation-hardened edge-ML inference test
chip.

**Target** YOLOv8n, 3,151,904 parameters after BatchNorm fusion, 64 `nn.Conv2d`
layers, 100,860,928 bits. Conv weights (the injection targets) are 3,146,176.

| golden baseline | images | mAP50-95 |
|---|---|---|
| `coco128` | 128 | 0.4451 |
| `val2017` | 5,000 | **0.3684** |

Sweeps use coco128 for speed (~1.5 s per evaluation vs 26 s); 0.3684 is the number
to report.

## Pages

| page | what it is |
|---|---|
| [RadHard Edge ML Inference](https://claude.ai/artifact/MDFHVxUWta1jqd9MKk34Kv) | the project overview: goals, the chip, progress, where we need people, related work |
| [WeightSentry Setup](https://claude.ai/artifact/PaQ535jDTSBX49g3Jr6jzm) | this repo's setup guide as a page, same content as GETTING_STARTED.md |

## Setup

See **[GETTING_STARTED.md](GETTING_STARTED.md)**, or the page above. Short version:

```bash
./setup.sh --install     # once: create .venv, install pinned deps
source setup.sh          # every new shell: PATH, PYTHONPATH, tool licences
```

## Layout

```
src/                 injection harness   fi_lib.py  campaign.py  campaign_act.py  shield.py
hw/                  RTL, verification, synthesis    <- current work
analysis/            main campaign       summarize.py  plot_layers.py  analyze.py
analysis/blast/      blast radius: how much of the output one fault changes
analysis/geometry/   box geometry and SDC event identity
analysis/multibit/   accumulated faults, magnitude stratification, cross-model census
analysis/fp16/       what the chip should check in FP16, and how tightly
analysis/partition/  splitting the model toward FPGA fabric
demos/               superseded one-off scripts from the exploratory phase
results/             campaign CSVs and logs  (gitignored)
figures/             plots  (tracked)
```

Each `analysis/` subdirectory has its own README with the method, the reproduction
commands and the full tables for that sweep. Harness details are in
**[IMPLEMENTATION.md](IMPLEMENTATION.md)**; the hardware flow is in
**[hw/README.md](hw/README.md)**.

```bash
./src/campaign.py 16 30                 # weight campaign at bit 30
./src/campaign_act.py persistent 16 30  # activation campaign
./analysis/summarize.py                 # all cross-campaign tables
cd hw && make test && make test-read    # RTL equivalence and read path
```

---

# Current work: a protected conv engine test chip

One convolution engine with a weight SRAM, and selectable protection on both the
stored weights and the arithmetic. The chip measures what each protection costs
and what it misses, under on-chip fault injection and under a beam, including
multi-bit upsets that the software campaigns cannot produce.

| surface | protection | state |
|---|---|---|
| weight SRAM | selectable: none, exponent bound, 2-bit zero-space replica, SECDED | bound and SECDED in RTL |
| compute path | ABFT checksum lane over an exact wide accumulator | planned |
| control | TMR | bound table done |
| selected bit columns | a more robust SRAM cell | under discussion |

```
S0  address generate          weight address, bound address
S1  SRAM read                 22-bit word: FP16[15:0] + Hamming[20:16] + parity[21]
S2  inject + check            address-gated XOR, then SECDED decode || bound check
S3  MAC                       8 lanes, accumulate, compare
```

Both weight checkers see the same faulted read, so SECDED's syndrome scores
every bound-check verdict as caught, missed, false or clean.

Measured so far:

- **Storage.** Per-channel exponent bounds need 64 B on a 64x64x3x3 layer
  against 27.0 kB of SECDED check bits, 432x less metadata.
- **Gates.** The FP16 exponent check is 28 cells; the published candidate search
  would add 161 and never changes the result.
- **Compute path.** An ABFT checksum is exact with a fixed-point accumulator of
  about 60 bits, and flags 98.4% of 16-bit bursts in one row.
- **Verification.** 7,680 equivalence vectors with 0 mismatches; all 22
  single-bit and 924 double-bit patterns against SECDED.

Details, open decisions and the work tracker are in
**[hw/README.md](hw/README.md)**; the supporting measurements are in
**[analysis/fp16/](analysis/fp16/)**.

**Taking a step:** the [tracker page](https://mg-04.github.io/projects/radhard-cnn/)
shows the work. Put your name on a line of
[hw/owners.toml](https://github.com/mg-04/yolov8-project/edit/main/hw/owners.toml)
and commit to `main`.

---

# Established by the software campaigns

18,432 injections across three campaigns, six bit positions and 64 layers, plus
focused magnitude, accumulation, geometry and cross-model sweeps. The full tables
live with the code that produces them. Condensed:

1. **Risk concentrates in one bit position.** Sampling uniformly over the parameter
   store, `p = (1/32)(95.49%) + (31/32)(0.21%) = 3.18%`. **Bit 30 — the exponent
   MSB — is 93% of random-fault risk.** An injection containing a bit-30 flip
   corrupts ~95% of images; one without corrupts 0.2%.

2. **The mechanism is FP32 magnitude duality.** A flip grows or shrinks a weight
   depending on whether the bit is already set. Almost every weight has `|w| < 2`,
   so bit 30 is clear and flipping it scales by 2^128. The 453 weights with
   `|w| >= 2` (0.0144%) invert this and are damageable at nine positions instead of
   one, confirmed by magnitude-stratified sampling at 85x. Those weights never
   produce NaN — **the most vulnerable weights are also the most silent.**

3. **Corruption is overwhelmingly silent.** DUE = 0.00% at 9 of 10 bit positions.
   Only bit 30 produces NaN/Inf, in 6.65% of cases. At 16 accumulated faults the
   model is wrong on 41% of images and announces it 6.5% of the time.

4. **Accumulated faults compose independently.** `P(corrupt|N) = 1-(1-0.0320)^N`
   fits across a 32x span, lift 1.00 ± 0.06. **N50 = 21 faults.** Single-fault
   characterisation fully predicts multi-fault behaviour.

5. **Damage is bimodal, not graded.** Benign injections move boxes 0.02 px median;
   SDC injections 16.23 px. A monitor watching box stability sees nothing until an
   object is simply gone.

6. **A range check suffices for random faults.** A bit-30 flip on a normal weight
   yields `|w| ~ 1e36` against a largest legitimate conv weight of 17.494. One
   comparison per weight removes 93% of risk with zero false positives — which is
   what the chip implements. Adversarial faults are a different threat model and
   need partitioning; see [analysis/partition/](analysis/partition/).

7. **What does not work:** NaN/Inf detection (blind to 9 of 10 bits, and 42% of the
   DUE it does raise had correct detections anyway); confidence thresholding (77% of
   phantom detections sit at confidence exactly 1.000); box-geometry monitoring
   (bimodal, per 5).

8. **Larger models are ~20x less reliable.** Bit 30 is exactly size-invariant while
   memory footprint grows linearly, so scale dilutes only the ~7% of risk that was
   never the problem. A census across yolov8n/x, yolo11x, yolov9e, yolov10x and
   rtdetr-l finds every CNN detector carries the same signature — the first conv
   holds 35-38% of its weights at `|w| >= 2`, making it a **BatchNorm-fusion
   artifact, not a YOLOv8 quirk.** RT-DETR breaks the pattern: no small dense layer
   to shield, so partitioning does not transfer to transformer detectors.

| where | what it answers |
|---|---|
| [analysis/](analysis/) | per-bit and per-layer sensitivity, all three campaigns |
| [analysis/blast/](analysis/blast/) | weight faults are global (~100% of anchors), activation faults local (median 3.6%) |
| [analysis/geometry/](analysis/geometry/) | how far boxes move, which objects are lost or invented |
| [analysis/multibit/](analysis/multibit/) | accumulation, magnitude stratification, cross-model census |
| [analysis/partition/](analysis/partition/) | the trust boundary and the ladder toward FPGA fabric |

## Limitations

- The 16-layer sweep omits `model.22.cv3.{0,1,2}.1` and `cv2.0.1`, which hold 208 of
  the 453 high-magnitude weights. Their behaviour at bits 29/28/27 is inferred from
  the mechanism, not measured.
- Per-layer rates rest on 16 weight samples per (layer, bit), roughly ±12 pp. Images
  within one injection are near-perfectly correlated (ICC ~ 1.00), so effective
  sample size is the injection count.
- Single model, single dataset. The magnitude-duality mechanism is a property of
  IEEE-754 and should generalise; the specific layer rankings will not.
- Out of scope throughout: compute-unit faults (needs NVBitFI), control-path and
  addressing faults, and input-image faults. Multi-bit upsets are out of scope *in
  simulation* — measuring them is what the chip is for.
- Synthesis numbers are generic gates, not LUTs or µm². The ratios are sound;
  absolute area and any Fmax need a standard-cell flow and place-and-route.
