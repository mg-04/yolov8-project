# FP16 protection: what the chip should check, and how precisely

Everything in [`../sentry/`](../sentry/) is FP32 software. This folder answers the
FP16 questions the tapeout faces: where protection goes (weights, activations,
compute path) and how tight each check needs to be.

Read [../../README.md](../../README.md) first for the fault model and metrics, and
[../../hw/README.md](../../hw/README.md) for the chip this informs.

## Scripts

| script | question |
|---|---|
| `weight_census.py` | is there an exponent bit no trained weight ever sets? |
| `act_census.py` | does the same trick work on activations? |
| `tolerance_sweep.py` | how large an error does each layer tolerate? |
| `shadow_sim.py` | how coarse can an interval-arithmetic shadow be? |
| `output_bound.py` | bound the MAC output's exponent |
| `margin.py` | joins tolerance and shadow: is the checker tighter than the need? |
| `abft_threshold.py` | how tight is an ABFT checksum, by arithmetic? |
| `abft_multi.py` | does ABFT hold under multi-bit faults? |
| `acc_width.py` | how wide must an exact accumulator be? |
| `mantissa_cost.py` | what does stealing low mantissa bits cost in accuracy? |

```bash
./analysis/fp16/weight_census.py                       # all checkpoints present
./analysis/fp16/act_census.py 32                       # n_images
./analysis/fp16/tolerance_sweep.py --images 64 --sites 4 --layers all
./analysis/fp16/shadow_sim.py --all --positions 250
./analysis/fp16/output_bound.py --images 32
./analysis/fp16/margin.py --onset 10
./analysis/fp16/abft_threshold.py
./analysis/fp16/abft_multi.py
./analysis/fp16/acc_width.py 32
./analysis/fp16/mantissa_cost.py 127
```

CSV outputs land in [`../../results/`](../../results/) as `fp16_*.csv`. The full
tolerance run is 131,072 inferences, about 11 minutes on a 4070.

> **Hooks must go on the core model.** `YOLO.predict()` wraps the net in an
> `AutoBackend` holding a different `DetectionModel`. A hook registered after the
> first `predict()` never fires, which reads as perfect fault tolerance. Use
> `fi_lib.make_detector`.

## Where this leaves the chip

| surface | mechanism | cost | why |
|---|---|---|---|
| weight read | bit-4 gate + per-channel `emax` | 1 gate + 11 KB | exact, no accuracy cost, residual below \|w\| = 1 |
| weight read, optional | exponent-MSB replica in 2 mantissa bits | no memory | 4 borderline detections of 638 changed |
| compute path | ABFT checksum lane, exact wide accumulator | 1 lane in 9, about 60-bit accumulators | exact check, covers multi-bit and wrong-address reads |
| activation store | SECDED | free in the 22-bit word | bounds catch 44.9% and leak to x256 |
| control | TMR | | a wrong-but-valid read passes every value check |

ECC is not a compute-path option: a fault inside a multiplier yields a wrong
value that is then correctly encoded.

ABFT does not see a corrupted input activation, because both sides of the check
use the same wrong value. That gap is open.

---

## 1 · Census

### Weights: one gate catches the catastrophe

`weight_census.py`, exhaustive over every conv weight, 0→1 exponent flips only
(a 1→0 flip shrinks the weight and is benign).

| model | weights | channels | channels with any \|w\| ≥ 2 | free gate | + per-channel table | missed |
|---|---|---|---|---|---|---|
| yolov8n | 3.1 M | 5,729 | **1** | 32.61% | 32.84% | 34.55% |
| yolov8s | 11.0 M | 10,449 | 1 | 32.79% | 34.06% | 33.15% |
| yolov8m | 25.5 M | 16,993 | 1 | 32.70% | 33.43% | 33.87% |
| yolov8l | 42.7 M | 23,665 | 1 | 32.15% | 32.47% | 35.37% |
| yolov8x | 66.3 M | 29,473 | 1 | 31.68% | 31.79% | 36.53% |
| yolov9e | 56.1 M | 54,769 | 1 | 31.13% | 31.99% | 36.88% |
| yolov10x | 30.6 M | 71,665 | 1 | 32.18% | 33.24% | 34.58% |
| yolo11x | 54.9 M | 47,185 | 1 | 31.24% | 31.65% | 37.11% |
| rtdetr-l | 24.8 M | 33,600 | **0** | 33.87% | 28.63% | 37.51% |

Exponent bit 4 (|w| ≥ 2) is clear in every output channel but one, in every
model. "Bit 4 must be zero" is therefore one AND gate with no stored metadata,
no accuracy cost and no state to corrupt.

Pooled per bit (292 M damaging flips over all nine models):

| bit | magnitude | flips | free gate | + table | missed |
|---|---|---|---|---|---|
| 4 | ×65536 | 94,256,725 | **100%** | 0 | 0 |
| 3 | ×256 | 72,057,424 | 28 | 69,751,430 | 2,305,966 |
| 2 | ×16 | 33,790,145 | 28 | 17,260,517 | 16,529,600 |
| 1 | ×4 | 45,522,113 | 12 | 3,313,223 | 42,208,878 |
| 0 | ×2 | 46,598,237 | 20 | 364,336 | 46,233,881 |

The gate catches all of the ×65536 class and all NaN/Inf (every FP16 NaN has bit
4 set). The per-channel table earns its 11 KB on ×256 and ×16. On yolov8n, what
escapes both never exceeds |w′| = 0.997.

### Activations: the trick does not transfer

`act_census.py 32`, 64 conv layers, about 1.1 B values.

- No forbidden bit exists; 62 of 64 layers legitimately exceed |a| = 2.
- A per-layer bound at the observed max (Ranger's policy) catches **44.9%**, and
  the largest escaping value is around 256.
- Weights are fixed, so a bound on them is exact. Activations are
  data-dependent, so a bound is an estimate from a sample.

So the chip does not bound-check the activation region.

## 2 · Tolerance

`tolerance_sweep.py` → `results/fp16_tolerance.csv`. One element of one conv
output is perturbed by a multiple of that layer's median |y|; damage is the
fraction of trials no longer `masked`. 64 layers, 8 magnitudes, 256 trials per
cell.

Damage onset, the first magnitude at which ≥10% of trials change:

| onset | layers |
|---|---|
| **1×** | 3: the class-output convs `model.22.cv3.{0,1,2}.2` |
| 10× | 3 |
| **30×** | **22** |
| 100× | 15 |
| 300× | 9 |
| 1000× | 2 |
| 3000× | 1 |
| never reached | 9 |

The class-output convs break at 1× because a corrupted class logit poisons NMS
ranking globally. The bulk of the network sits at 30–100×. Role matters more
than depth.

## 3 · Compute-path checkers

A detector is adequate for a layer when the smallest error it can see sits
below the smallest error the layer cannot absorb.

### ABFT (chosen)

`abft_threshold.py`, `abft_multi.py`, on `model.15.m.0.cv1.conv`. The sum of
the outputs across channels is compared with one extra dot product against a
precomputed checksum weight.

| accumulate in | mismatch with no fault (p99.9, × output scale) |
|---|---|
| bf16 | 0.594 |
| FP16 | 0.082 |
| FP32 | 1.0e-5 |
| exact | 0 |

That clean mismatch is the detection threshold. FP16 arithmetic is already 33×
tighter than the m=2 shadow below, and exact arithmetic makes it an equality
check.

Multi-bit faults, exact arithmetic, 3,000 trials per cell:

| flipped bits | scattered across rows | all in one row |
|---|---|---|
| 1–2 | 100% | 100% |
| 4 | 100% | 99.83% |
| 8 | 100% | 99.57% |
| 16 | 100% | 98.37% |

### Interval shadow

`shadow_sim.py`, `margin.py` → `results/fp16_shadow.csv`. A reduced-precision
interval copy, as CosmIC uses on an FFT. In a conv the interval accumulates the
sum of magnitudes while the answer is the signed sum, so cancellation (median
11×, max 644×) sets the width. The shadow accumulator must be wide, and both
operands are intervals.

| shadow mantissa | multiplier area | layers adequate | worst margin | median margin |
|---|---|---|---|---|
| m=1 | 0.07× | 64/64 | 1.2× | |
| **m=2** | **0.15×** | **64/64** | **2.6×** | **23×** |
| m=4 | 0.41× | 64/64 | 9.6× | 85× |
| m=6 | 0.81× | 64/64 | 37× | |
| m=10 | 2.00× | 64/64 | 862× | |

Adequate everywhere, but looser than ABFT at higher cost.

### Output exponent bound

`output_bound.py` → `results/fp16_output_bound.csv`. One comparator per lane
against a stored ceiling on |y|.

| bound | metadata | layers adequate | fails |
|---|---|---|---|
| per-layer | 40 bytes | 58/64 | 3 backbone (marginal) + 3 class heads |
| per-channel | 3.6 KB | 61/64 | the 3 class heads |

No bound of any tightness works on the class heads (onset 1× against a 1.6–2.3×
threshold).

## 4 · Accumulator width

`acc_width.py 32` → `results/fp16_acc_width.csv`. FP16 storage with an exact
fixed-point accumulator, rounded once at the end.

- Weights and activations both reach FP16 subnormals in nearly every layer, so
  there is no narrow exponent range to exploit.
- The largest accumulated magnitude is below 2^6, so few integer bits are
  needed.
- An exact accumulator needs **42 to 58 bits** (median 55), including sign and
  3 bits for the checksum lane.

| window | worst-layer mismatch bound (× output scale) |
|---|---|
| 24 bits | 0.083 |
| 32 bits | 3.3e-4 |
| 40 bits | 1.3e-6 |
| 58 bits | 0 |

The truncated rows are worst-case bounds, not measured mismatches.

## 5 · Mantissa stealing

`mantissa_cost.py 127`. Every conv weight modified, no faults, 638 baseline
detections.

| bits | stolen bits set by | lost | phantom | class flips | images masked / benign / changed |
|---|---|---|---|---|---|
| 2 | zeroed | 12 | 0 | 2 | 99 / 15 / 13 |
| 2 | **rounded** | **0** | **4** | **0** | 118 / 5 / 4 |
| 2 | random | 5 | 1 | 2 | 104 / 16 / 7 |
| 5 | zeroed | 115 | 5 | 2 | 13 / 48 / 66 |
| 5 | rounded | 25 | 15 | 0 | 35 / 59 / 33 |
| 5 | random | 28 | 18 | 7 | 5 / 81 / 41 |

Zeroing shrinks every weight and overstates the cost. With rounding, 2 bits is
negligible and 5 bits changes roughly 4–7% of detections.

## Caveats

- **Single fault per inference**, except `abft_multi.py`.
- ABFT numbers come from one layer, and the checksum lane has not been
  simulated on the chip's loop nest.
- `acc_width.py` uses unfused weights and the largest value seen in 32 images;
  the design needs headroom and an overflow flag.
- Tolerance is scored per image by `fi_lib.outcome()`, not by mAP. 256 trials
  per cell places an onset within a factor of about 3.
- Mantissa cost is relative to the FP16 model, not mAP; affected detections are
  probably near the confidence threshold.
- Shadow statistics come from 4 images and 250 positions per layer on a 26×26
  crop, simulated in float64 with directed rounding, not RTL.
- The activation census uses 32 images; more images widen the bounds and make
  coverage worse.
