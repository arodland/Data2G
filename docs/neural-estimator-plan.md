# Neural channel estimator: plan to production

Status: phases 1 and 2 approved 2026-12-18 and under way. Nothing is on the live path. Later phases each need approval
at their gate.

**TLDR.** A small network that corrects the LMMSE channel estimate gains 6-8% on ordinary fading and 23-60% on fast
or long-delay channels, in paired sessions, with no cell significantly worse. The plan is to find the smallest
version that keeps the gain, then ship that. If one fits a Raspberry Pi, every station gets it and there is no setting.

- It is receiver-only. No on-air change, no version bump, and a peer can't tell.
- Three things stand between the study and a release: size, the gear shifter's measurements, and robustness to what it
  never saw in training.
- Each phase ends in a gate. Failing one stops the work or narrows it.

## Where it stands

Study code: `scripts/nn_rx_*.py` on branch `nn-rx-study`. The net is a ResNet over the (symbol, carrier) grid: 10
blocks, 64 channels, 748k weights. It outputs a correction to h and a variance per cell. The demapper, LDPC and HARQ
are unchanged.

Paired sessions, seeds 12-23, 600 s, PEP 5, against LMMSE + DD:

| cell | delivered |
|---|---|
| lowlat-d 20 dB, nvis4 10 dB | +60% |
| lowlat-d 10 dB, hilat-m 10 dB | +28%, +23% |
| nvis-d 10 dB | +13% |
| mpd 0 dB, mpp 10 dB, mpp 0 dB | +8%, +6%, +6% |
| awgn, mpg, mpd 10 dB, two +25 dB carriers | level |

On 20 on-air soundings of slow, nearly flat paths: 1179 codewords against 1173, soft-bit information better on average
in all 16 recordings with w/w48 data bursts.

What the study taught:

- **Most of the gain is in the pilots.** A net that never sees the data cells kept about 90% of it on mpp, mpd and
  nvis-d, and 70-88% at 10 Hz.
- **With the net, DD adds almost nothing.** At most 8 codewords on seven of eight decode sets. The eighth is a steady
  tone, where DD recovers 40 (qpsk). DD's budget is 1 s, so dropping it may pay for the net on a slow machine.
- **The shifter is half the story.** Feeding it the LMMSE's measurements while decoding with the net cut lowlat-d's
  gain from +83% to +18%. Feeding it the net's cost 28% under carriers, with every codeword decoded.
- **Unseen conditions can hurt.** An early net lost up to 3 dB on a 3-path channel it had not trained on.

Not covered today: n10 and n4, the polar control modes, FM, CPM.

## Phase 1: a better teacher

Distilled nets inherit the teacher's faults, so fix those first. Study code only.

- Training data: add carriers, impulses, AGC, receiver filters narrower than the band (KiwiSDR 300-2700 Hz) and an
  overdriven transmitter, to today's two-path, general-multipath and four-ray mix. Record commands and seeds as
  `docs/outcome-training-data.md` does.
- Include n10 and n4, whose pilot layout differs, as a separate arm.
- Try a wider net. If it gains nothing, 748k weights is already the ceiling.
- Keep some families out of training for good: diffuse modes, hilat-d, and every recording.

**Gate:** no held-out family worse than LMMSE + DD by more than 0.2 dB at the 10% point, and no loss on today's cells.

**Passed, 2026-12-18** (`t2`, 748k weights, 229k bursts, fine-tuned from the study's net). On 20 decode sets no mode is
over 1% of codewords or 0.2 dB at the 90% point behind LMMSE + DD, with or without DD after it. Totals: 30,887
codewords today, 34,174 with the study's net, 35,268 with this one. DD after it adds 0.2%. Paired sessions, 12 seeds x
600 s, PEP 5, the header fix on in both:

| cell | 2400 Hz, seeds 0-11 | fresh seeds 12-23 | 500 Hz cap, seeds 0-11 | fresh seeds 12-23 |
|---|---|---|---|---|
| hilat-m 10 dB | +32 ± 2% | +33 ± 2% | 40 -> 159 bps | 41 -> 164 bps |
| nvis4 10 dB | +68 ± 7% | +56 ± 8% | +14 ± 8% | +3 ± 6% |
| lowlat-d 20 dB | +66 ± 5% | +65 ± 7% | | |
| lowlat-d 10 dB | +24 ± 7% | +43 ± 8% | | |
| hilat-m 20 dB | +13 ± 4% | +10 ± 2% | | |
| nvis-d 10 dB | +10 ± 3% | +16 ± 5% | | |
| mpd 0 dB | +7 ± 2% | +7 ± 3% | +6 ± 2% | +4 ± 2% |
| mpd 10 dB | +1 ± 1% | +1 ± 1% | +17 ± 4% | +14 ± 2% |
| mpp 0 dB | +4 ± 1% | +4 ± 1% | 0 | 0 |
| mpp 10 dB | +5 ± 2% | +6 ± 1% | +3 ± 1% | +3 ± 1% |
| mpp 10 dB, impulses | +4 ± 2% | +6 ± 2% | | |

Level on both seed sets: awgn, mpg, mpd4, and two +25 dB carriers on awgn and mpp. The 500 Hz gain on nvis4 did not
repeat.

On air (OE1EKG, 20 recordings): 1185 codewords against 1173. Not done: a wider net.

## Phase 2: distillation

How much of the gain survives at what size? Arithmetic for a 12 s w48 burst, and time on one Ryzen 9900X thread
(PyTorch):

| student | weights | GMAC | desktop |
|---|---|---|---|
| teacher, 64 ch x 10 | 748k | 17.8 | 143 ms |
| 32 ch x 10 | 190k | 4.5 | 40 ms |
| 32 ch x 6 | 115k | 2.7 | 25 ms |
| 24 ch x 6 | 66k | 1.5 | 22 ms |
| 16 ch x 6 | 30k | 0.7 | 7 ms |
| 32 ch x 6, separable 5x5 | 27k | 0.6 | 12 ms |
| 24 ch x 4, separable 5x5 | 13k | 0.3 | 7 ms |

Separable layers save arithmetic but run 2-3 times slower per operation, so time decides, not GMAC.

- **Loss:** the true bits, plus the teacher's bit probabilities and its h.
- **Control:** every student is also trained from scratch on the same data and steps. Labels are free in simulation,
  so distillation has to beat plain small training to earn its place.
- **No whole-burst normalization.** Today's group norm averages over the burst, so results depend on its length and it
  can't run on part of one. Students use a fixed or per-frame scale, and ReLU.
- **Narrower jobs, if size alone falls short:** pilots only; or int8 weights.
- **Runtime and Pi timing early,** with random weights, before any student is chosen: see below.

### Which runtime

The runtime decides how large a net fits, so it is compared here, not after. Same nets, same inputs, on the CM4 and
the desktop, 1 and 2 threads.

| option | for | against |
|---|---|---|
| Hand-written layers | No dependency. Builds wherever we build. Same pattern as the outcome model. | We write and tune NEON and AVX kernels. Likely the slowest, most of all on int8. |
| LiteRT (Apache 2.0) | Tuned kernels through XNNPACK, int8 support, converts from PyTorch, the natural choice on Android. The maintainer has found it faster than ONNX Runtime across small devices. | Adds about 10-20 MB a platform going by its Python packages. A second file format and converter to keep. |
| ONNX Runtime (MIT) | Tuned kernels, the widest prebuilt C++ packages, simple export from PyTorch. | Similar size. Kept as the comparison, not the favourite. |
| XNNPACK alone (BSD-style) | LiteRT's CPU kernels without its model runtime. Weights stay in our generated tables. | We write the graph setup. Its API is less settled, so we pin a commit. |

What to settle for each:

- **Speed:** p50 and worst case for a 12 s burst, float and int8, and start-up time.
- **Platforms.** We ship Linux x86-64, arm64 and armhf, macOS on both architectures, Windows and Android. As of
  2026-12-18 neither LiteRT's nor ONNX Runtime's published packages include Linux armhf or Intel macOS. Either needs a
  source build there, or those platforms go without the net.
- **Same results everywhere.** Kernels differ by CPU, so outputs differ in the last digits. Check that decodes agree
  away from threshold.
- **Threads:** it has to live inside our pool's thread limit, not beside it.
- **Package size and build time** in CI.

Rule: take hand-written layers if they are within 2x of the fastest at the size that ships. Otherwise take the fastest
that builds on every platform that gets the net, LiteRT first if it's close. A runtime is a new dependency, so it
needs your approval (AGENTS.md section 9).

**Measured, 2026-12-18.** Milliseconds for a 12 s w48 burst on the CM4 (Cortex-A72, no dot-product instructions):
median of 7 runs, the better of two rounds, 1 thread / 2 threads. Random weights, no normalization. Code:
`scripts/nnrt/`.

| student | hand-written, float | ONNX Runtime, float | LiteRT, float | ONNX Runtime, int8 | LiteRT, int8 |
|---|---|---|---|---|---|
| 24 ch x 4, separable | 191 / 113 | 247 / 145 | 113 / 70 | 129 / 76 | 120 / 80 |
| 16 ch x 6 | 201 / 114 | 334 / 174 | 238 / 127 | 195 / 144 | 145 / 125 |
| 32 ch x 6, separable | 373 / 222 | 488 / 290 | 224 / 134 | 220 / 128 | 227 / 154 |
| 24 ch x 6 | 409 / 221 | 528 / 255 | 372 / 210 | 367 / 207 | 289 / 174 |
| 32 ch x 6 | 655 / 365 | 827 / 412 | 633 / 342 | 561 / 310 | 421 / 250 |
| 32 ch x 10 | 1076 / 596 | 1362 / 676 | 1030 / 562 | 921 / 507 | 695 / 411 |
| 64 ch x 10 (the teacher) | 3918 / 2077 | 4717 / 2336 | 3779 / 1986 | 2250 / 1150 | 2366 / 1301 |

- LiteRT beats ONNX Runtime at every size in float: 15-30% less time on full convolutions, 50% on separable ones.
- One short NEON kernel matches LiteRT float on full convolutions (16% faster to 10% slower), and takes 60-70% longer
  on separable ones.
- int8 saves up to a third on full convolutions and nothing on separable ones. What it costs in accuracy needs a
  trained net.
- Within 0.3 s on two threads: everything up to 24 ch x 6, and 32 ch x 6 in int8.
- By the rule above, hand-written layers win for now: within 2x of the fastest at every size up to 32 ch x 10.

### Ranking and gate

**Fallback, decided 2026-12-18.** If no student that fits the Pi keeps 80% of the teacher's gain, two nets go
forward: the best student that does fit, and the teacher or any variant that keeps 90% or more. The receiver chooses
between them by machine.

**So far, 2026-12-18.** Share of the teacher's gain kept (sessions: seeds 0-11):

| student | mean log session gain, 2400 Hz | the same, 500 Hz cap | burst BMI, mpd / hilat-m / n10 hilat-m | CM4, 2 threads |
|---|---|---|---|---|
| the teacher's shape, 12,000 steps | 75% | 73% | 83 / 70 / 63% | ~2 s |
| 24 ch x 6, 12,000 steps | 45% | 31% | 56 / 37 / 21% | 229 ms |
| 48 ch x 6 on 2 x 2 cells, 60,000 steps | 64% | 57% | 81 / 65 / 43% | 200 ms |
| 48 ch x 10 on 2 x 2 cells, 60,000 steps | 66% | 68% | 87 / 72 / 54% | 319 ms, int8 210 ms |

**After 200,000 steps, 24 seeds (0-23), 600 s, PEP 5, `gnet`, against the teacher under the same rule:** 48 ch x 6
keeps 83% at 2400 Hz and 63% under the 500 Hz cap, 48 ch x 10 82% and 68%. The gate is met at 2400 Hz. Under the cap
hilat-m 10 dB is most of the gap (today 40 bps, teacher 162, students 93 and 99). mpd 10 dB is -0.8 ± 0.4% and
-0.6 ± 0.5%, the teacher +1.5 ± 0.7%.

**After 300,000 more steps, the same 24 seeds.** Share of the teacher's gain, with 90% intervals (bootstrap over seeds):

| student | 2400 Hz | 500 Hz cap |
|---|---|---|
| 48 ch x 6, 200,000 steps | 83% (78-88) | 63% (57-69) |
| 48 ch x 6, 500,000 steps | 78% (74-83) | 73% (68-78) |
| 48 ch x 10, 200,000 steps | 82% (78-87) | 68% (63-72) |
| 48 ch x 10, 500,000 steps | 83% (79-88) | 72% (67-77) |

None keeps 80% under the cap, so the two-net fallback applies. 48 ch x 10 is not measurably better than 48 ch x 6,
which needs no int8. mpd 10 dB is level with today for the 500,000-step nets (0.0 ± 0.5%, -0.3 ± 0.6%). Training
longer has little left to give: 1-5 points of burst BMI share for the last 300,000 steps.

The 500,000-step nets pass the phase 1 gate on single bursts: 33,892 codewords for 48 ch x 6 and 34,089 for 48 ch x 10
without DD, against 30,887 today, no mode worse. On air (OE1EKG) 1182 and 1184 against 1173.

**Proposed for phase 3:** 48 ch x 6 at 500,000 steps for the Pi, the teacher for faster machines.

| net | file (in the study's ignored `runs/nnrx/`) | SHA-256, first 16 |
|---|---|---|
| 48 ch x 6 on 2 x 2 cells | `k16_p22-f48x6-soft.pt` | `40abe802228d68d8` |
| the teacher | `t2.pt` | `1fca9d637394415f` |

Recipe: teacher `t2`; data imp0-3, trainL0-1, impn; `nn_rx_distill --crop 64 --kinds fadeest --steps 200000`, then
`--init` from it with `--kinds soft --lr 1e-3 --steps 300000`.

The two 200,000-step nets pass the phase 1 gate on single bursts: on 20 decode sets no mode is over 1% of codewords or 0.2 dB
at the 90% point behind LMMSE + DD. Totals without DD: 30,887 today (with DD), 33,735 for 48 ch x 6, 33,952 for
48 ch x 10, 35,268 for the teacher. DD after them adds 0.4-0.5%. On air (OE1EKG): 1182 and 1184 codewords against 1173;
the teacher 1185.

Both 48 ch students lost 2-3% on mpd 10 dB at 2400 Hz. The cause was the gear shifter's input, the lower of the net's
and the LMMSE's error per cell, which reads high. With the net's own estimate, and the LMMSE's on a burst with a tone
flagged (`NNRX_MEASURE=gnet`), 48 ch x 10 goes from 66 to 70% at 2400 Hz (68 to 67% under the cap) and mpd 10 dB is
-0.9 ± 0.5% (24 seeds). The LMMSE's estimate throughout keeps only 44%: the shifter must see the better estimate on
10 Hz fading.

- The soft-decision inputs (the likely symbol, and its pull on the channel) mattered most. Without them a 24 ch x 6
  student was worse than LMMSE on most sets after 2,000 steps.
- Burst BMI share tracks session share, so short runs can rank students.
- A second small net starting from the first one's estimate adds nothing: two passes of 48 ch x 6 on 2 x 2 cells
  score 62 / 39 / 19%.
- The teacher's help is worth a lot: without it the 48 ch x 6 net keeps 40 / 11 / 9% after 12,000 steps. Fading its
  terms out between 20% and 60% of the run changes nothing at that length (within 3 points, the run-to-run noise).
- Training length was the limit. Burst BMI shares after 60,000 steps on all 229k bursts, the estimate term fading out
  (constant is level or up to 6 points lower): mpd / hilat-m / lowlat-d / n10 hilat-m 81 / 65 / 71 / 43% for 48 ch x 6
  on 2 x 2 cells, 87 / 72 / 76 / 54% for 48 ch x 10.
- int8 weights cost nothing. int8 activations cost 1-6% of the BMI gain, and about 20% of the small one on mpp
  (simulated, `scripts/nn_rx_int8.py`). 48 ch x 10 on 2 x 2 cells takes 210 ms in int8 on the CM4 (LiteRT).
- The local average does as well as burst-wide normalization, and works on a part of a burst.
- The hand-written kernel runs either at full speed or about 1.5x slower for a whole launch on the CM4: the CPU
  governor's clock (phase 4).


Rank by the share of the teacher's gain kept, first on decode sets, then in sessions for the best three.

**Gate, choosing what ships:**

| result | what ships |
|---|---|
| a student keeps 80% of the session gain within 0.3 s for a 12 s burst on a CM4 | one net for everyone, no setting |
| only a larger one does | the larger net, for capable machines, with a setting |
| nothing under 200k weights keeps half | the teacher, for capable machines, if phase 3 still favours it |

0.3 s is a target, not a measurement: the turnaround allows 1.3 s, and receive and the first decode already use part.

## Phase 3: safety and the gear shifter

- **Fall back per codeword.** If a codeword fails on the net's soft bits, decode it from the LMMSE (+ DD) as today.
  The CRC decides, so the net can't lose a codeword today's receiver gets, only the time to try both. Measure that
  time on failing bursts, where it is worst.
- **HARQ buffers** keep one estimate's soft bits when both fail. Study which.
- **Measurements.** The current guard uses the LMMSE's whenever a tone is flagged, and deep fades trip it on 48 of 75
  clean mpp bursts. Find a better tone test before retraining anything.
- **Retrain the outcome model once,** after the header fix (#539) and the net are both settled. The mix needs stations
  with and without the net, since both will exist.
- **The tone guard is provisional, decided 2026-12-19.** It makes the net's readings look like the LMMSE's to a model
  that has only seen those. The retrain's data uses the net's own readings with no guard (`NNRX_MEASURE=net`), single
  carriers included, and the guard is judged after it: the old and the new model, each with and without the guard, on
  the carrier cells and the clean ones. Drop the guard if the new model does as well without it.
- **Open:** the same reading then means different things at an off, lite and full station. If the model can't serve all
  three from the readings alone, give it the station's setting as an input.

**Measured, 2026-12-19** (`scripts/nn_rx_hook.py`; 24 seeds x 600 s, PEP 5, 2400 Hz unless stated):

- **Fallback.** On weak fading bursts sent twice (800 codewords) it loses nothing today's receiver reads, and rescues
  nothing either: the net had read all of it. In sessions it is neutral. It is insurance for channels outside the
  training set. One HARQ buffer, the net's, reads as many codewords as one per estimate.
- **The net's DD stays.** Without it lite loses 3% on hilat-m 10 dB.
- **Tone guard.** The gear shifter is calibrated to a reading that leaves a single carrier's interference out. The net
  reports it (8x the noise on flagged carriers, the LMMSE 0.02x), so with two +25 dB carriers on awgn both nets
  deliver 12-24% less. Giving up the net's reading for the whole burst fixes that and loses its gain on fading. The
  rule now (`cellcap`): the LMMSE's reading on the flagged carriers, and on a burst with one flagged no other cell's
  error over the LMMSE's. awgn with carriers is then level (-0.1 to -1.1%), mpd with carriers +4%.

**Gate run, 2026-12-19:** seeds 24-47, used for nothing before; 600 s, PEP 5; fallback, the net's DD, `cellcap`; today's
outcome model. Passed on these cells: none is worse by 2 SE (worst: lite, awgn 10 dB with carriers, -0.25%, 1.3 SE).

| cell | lite | full | | cell | lite | full |
|---|---|---|---|---|---|---|
| lowlat-d 20 dB | +72 ± 6% | +85 ± 6% | | mpp 10 dB | +0.2 ± 1.4% | +3.9 ± 1.3% |
| nvis4 10 dB | +52 ± 5% | +63 ± 5% | | mpp 10 dB, impulses | +2.9 ± 0.8% | +2.9 ± 0.9% |
| lowlat-d 10 dB | +39 ± 6% | +66 ± 4% | | mpp 0 dB | +2.3 ± 1.3% | +2.0 ± 1.0% |
| hilat-m 10 dB | +26 ± 2% | +29 ± 1% | | mpd 10 dB | +1.1 ± 0.8% | +1.4 ± 0.7% |
| nvis-d 10 dB | +15 ± 3% | +17 ± 3% | | mpg 0 dB | +0.1 ± 1.1% | +2.8 ± 1.3% |
| hilat-m 20 dB | +11 ± 2% | +16 ± 2% | | awgn 0 dB | +0.1% | +0.2% |
| mpd 0 dB | +5 ± 1% | +6 ± 1% | | 500 Hz cap, hilat-m 10 dB | 42 -> 106 bps | 42 -> 161 bps |
| carriers: hilat-m 10 dB | +20 ± 6% | +25 ± 6% | | 500 Hz cap, mpd 10 dB | +19 ± 3% | +19 ± 3% |

Lite keeps 80% of full's mean log gain at 2400 Hz and 74% under the cap.

The on-air presets, the same seeds and settings (lite / full): mpa 0, 10, 20 dB +2.7 / +1.5%, +0.9 / +1.1%,
+2.2 / +2.3%; mpl 0, 10, 20 dB +4.0 / +5.1%, +0.4 / +0.6%, +3.7 / +5.8%; under the cap mpa 10 dB +0.3 / +1.4%, mpl 10 dB
+5.0 / +7.2% (± 0.4-2.6%).

**Left in phase 3:** the outcome-model retrain, then judging the tone guard. Both wait for #539.

**Gate:** paired study on fresh seeds over today's 17 cells plus on-air presets: no cell worse by 2 SE, and the 10 Hz
gains hold.

**The retrain, 2026-12-19:** done, and the tone guard is gone. `nn1s_lcb05` (`docs/outcome-training-data.md`) was
trained on sessions with off, lite and full stations and the nets' own readings. Unguarded under it, cells with two
strong carriers deliver 5.7% (lite) and 6.4% (full) more than under the old model with the guard, clean cells 0.6% more.
It needs no input for the setting.

## Phase 4: into the receiver

**Python, 2026-12-19:** `data2g/neural.py`, `phy.NeuralRx`, `Engine.channel_estimator`, `data2g-host
--channel-estimator {off,lite,full}`. The weights are stored at half precision (0.55 and 1.4 MB): h and variance within
0.2% of the study's on eight bursts over every band. `scripts/nn_rx_*.py`, named throughout, are on the `nn-rx-study`
branch.

Two PRs, each behind a switch that defaults off.

**The setting, decided 2026-12-19:** `off` (today's LMMSE only), `lite` (48 ch x 6 on 2 x 2 cells) or `full` (the
teacher). The operator chooses; this replaces choosing by machine. `lite` and `full` both keep the per-codeword
fallback.

1. **Python** (normative). Plain numpy inference, weights in `data2g/codes_data/`, training provenance in docs. This
   stays the reference whatever the native runtime is, so Python gains no dependency.
2. **Native,** on the runtime phase 2 picked, behind one small interface (grid in, h and variance out).
   - Hand-written or XNNPACK: weights generated by `tools/gen_native_tables.py`. At the outcome model's 14 bytes of
     source per weight, 200k weights is under 3 MB.
   - LiteRT or ONNX Runtime: a model file made from the same weights by a checked-in tool, with CI checking that it is
     current, and the version pinned in `native/cmake/`.
   - If the runtime or model is missing, the station uses the LMMSE.

Single precision means native and Python differ in the last digits, as the LDPC phi does now. Parity is a tolerance on
h and variance, plus equal decodes away from threshold.

**Gate:** CM4 bench, burst end to payload, passing and failing bursts, against today's receiver. Streamed runs through
`receiver.Receiver`. Android and armhf builds.

**Done, 2026-12-20.** `native/core/neural`, hand-written, both nets. Differences from Python: h 1e-5, variance 1e-3.

CM4, 12 s w48 bursts, 2 threads, ms from burst end to payloads (`data2g-bench-rx --t-turn 1.0 --channel-estimator`):

| burst | off | lite | full |
|---|---|---|---|
| QPSK r1/2, mpp 15 dB: all read | 64 | 318 | 4298 |
| QPSK r1/2, hilat-m 8 dB: all read, `off` after 6 DD passes | 805 | 346 | 4328 |
| 16QAM r1/2, mpd 12 dB: `off` 0, lite 17, full 19 of 20 | 870 | 870 | 4532 |
| 16QAM r2/3, hilat-m 12 dB: none read | 864 | 863 | 4642 |

- lite's net takes 250 ms of that, within the 0.3 s target. full is too slow for a Pi 4 to reply in time.
- The second try without the net stops with DD's time. Before, a burst that failed altogether took 1.40 s.
- The 1.5x slower launches were the CPU governor (`schedutil`) holding the clock at 700 or 1000 of 1500 MHz. At
  700 MHz lite's net takes 520 ms.

**Tried and dropped, 2026-12-20: no net on a burst whose codewords all converge without it.** It skipped 55% of bursts,
but the gear shifter reads the net's estimate, and the outcome model was trained on those readings. Paired sessions
(seeds 23000-23011 and 24000-24011), gated against not, lite / full:

| cell | change |
|---|---|
| lowlat-d 10 dB | -7.3 +- 3.7% / -6.1 +- 4.5% |
| lowlat-d 20 dB | -7.3 +- 3.7% / -3.5 +- 3.1% |
| awgn 20 dB | -2.4 +- 0.3% / -1.9 +- 0.2% |
| awgn 20 dB, carriers | -4.9 +- 0.8% / -5.0 +- 0.7% |
| mean of 36 clean cells | -0.3% / -0.7% |

On a CM4 it would save lite 0.1-0.25 s of a cycle of about 13 s, so at most 2%. Retraining the model on gated stations
would be the lever. Under the 500 Hz cap the gate gained at awgn 10 dB (lite +9.3 +- 1.4%): there lite without it is
3.9 +- 2.0% under `off`, choosing 16QAM r3/4 where `off` chooses 64QAM r3/4. Open.

## What the nets learned (study, 2026-12-20)

`scripts/nn_interpret*.py`, 84-100 simulated bursts a cell (seeds 31000000 on), no DD. Channel error over the signal, dB:

| cell | off | true spread and delay range | echo profile from the pilots | lite | full | echoes known |
|---|---|---|---|---|---|---|
| hilat-m 10 dB | -6.9 | -7.0 | -9.8 | -11.0 | -11.2 | -10.9 |
| lowlat-d 15 dB | -4.1 | -5.2 | -7.3 | -8.2 | -9.4 | -10.7 |
| mpd 10 dB | -12.4 | -13.0 | -17.2 | -16.7 | -17.0 | -21.3 |
| mpp 10 dB | -16.8 | -16.7 | -19.1 | -18.6 | -19.2 | -24.1 |

- The nets place each echo. The LMMSE's prior is flat from the first to the last, so it passes the noise between them.
- "Echoes known" is the best a pilots-only estimator can do. full is there at 10 Hz Doppler; there is room on mpp, mpd.
- The profile column is a sketch (no defence against carriers, weak on n10). `SC_PDP` (branch `sc-pdp`) was the same
  idea in the receiver's filters: good decodes, mixed sessions, perhaps the gear shifter's model.
- On air, `equalizer.delay_support` drops echoes 15 dB under the strongest, at any SNR. With the filters' window opened
  to the guard interval, eight soundings read 391 codewords (off 370, lite 395, full 390). 16 of the 21 gained are three
  64-QAM bursts in the strongest recording, where the effect was found; the weak 7 MHz one lost 3. Needs new recordings
  and an SNR rule.

## Classical fixes and a training-mix fine-tune (study, 2026-12-20)

Branch `nn-interpret`. Classical, `scripts/nn_ladder.py` (40 seeds a cell, unseen channel families included):

- An echo-profile LMMSE (full joint solve) matches lite on most wideband cells and beats both nets on weak late echoes,
  but not lowlat-d or 500 Hz. In the receiver's own cheap filter it loses its gain (`SC_ECHO`, parked): that filter
  treats the delay components as independent within a sparse pilot comb, which a sharp prior breaks.
- `SC_WIDE_DB` (delay window to the guard interval on strong pilots): neutral in simulation but for late echoes; on
  eight soundings 386 codewords at 10 dB against 370 (always wide 391), nearly all from one recording.
- The receiver's noise estimate is high at 10 Hz (+1.7 dB wideband, +3 dB at 500 Hz), not low; correcting it alone
  gains nothing.
- A per-burst profile net (`scripts/nn_profile_net.py`) feeding the full LMMSE matches the true profile on 10 Hz cells,
  trails elsewhere (AWGN under off). Needs a cheap filter that takes a sharp prior before it could ship.

Fine-tunes (`scripts/nn_rx_distill.py`, `nn_rx_train.py`; data `scripts/nn_mix_data.py`: 30k late-echo bursts, 30k
n10/n4 fast fading, every original set): lite on the true bits from k16, full from t2. Paired sessions against the
installed nets, seeds 23000-23011 and 24000-24011, 600 s, PEP 5, nets in Python, outcome model nn1s_lcb05:

| cell | lite | full |
|---|---|---|
| 500 Hz cap, hilat-m 10 / 20 dB | +21.0 +- 6.8% / +18.7 +- 4.6% | -1.8 +- 3.1% / -0.1 +- 3.2% |
| 500 Hz cap, awgn 10 / 4 dB | +4.6 +- 1.5% / +1.4 +- 0.5% | +0.9 +- 0.9% / +0.1 +- 0.5% |
| full width, lowlat-d 20, nvis-d 10, hilat-m 10 | -3.2 +- 2.7%, -1.7 +- 1.1%, -1.2 +- 1.0% | +0.4, -0.3, 0.0% |
| full width, others (mpd, mpp, mpg, awgn, carriers) | within 1.3% | within 0.9% |

The new full is level, and not worth installing. The new lite wins at 500 Hz, the old lite's weakest place (it also
closes its -3.9% against off at awgn 10 under the cap), with a dip at full width that is under 2 SE in each cell.

Fresh seeds 25000-25011 and 26000-26011, full width, lite: the dip does not hold up. Pooled over 48 seeds: hilat-m 10
+0.3 +- 0.7%, nvis-d 10 -0.6 +- 0.9%, mpd +0.2 +- 0.3%, mpp +0.7 +- 0.8%; lowlat-d 20 -2.5 +- 1.9% stays open (1.3 SE).
On 24: hilat-m 20 -1.1 +- 0.8%, lowlat-d 10 -1.3 +- 3.3%, nvis4 -0.2 +- 2.4%. No third round, as decided.

## Phase 5: on air, then on by default

- Replay recordings through both receivers: the OE1EKG soundings and the volunteer stations' corpus. Use them to find
  bugs, not to tune.
- High-latitude tests with Finnish stations, once there are strong candidates. Nothing recorded so far can confirm the
  large gains, and auroral paths are where they should show. Soundings first: one recording scores every candidate
  against today's receiver on the same audio. Then sessions.
- One release with it off by default, then on.
- The off / lite / full setting lands in the desktop, web and Android front ends and the CLI together, with the user's guide.

## Risks

- **The simulator is the teacher's teacher.** Real fading may not reward what Watterson rewards. Phase 5 is the check.
- **The gains may be reachable in DSP.** A delay-profile prior recovered part of them on decode sets and little in
  sessions. Not worth more work unless distillation fails.
- **Upkeep.** A pilot layout, clipper or numerology change means retraining. The recipe has to be one command.

## Decisions (2026-12-18)

1. One net for everyone if it fits a Pi (0.3 s for a 12 s burst on a CM4), otherwise a setting.
2. A smaller net has to keep 80% of the gain.
3. 32-bit ARM Linux and Intel Macs may go without the net if the best runtime doesn't build there. They keep today's
   receiver.
4. Phases 1 and 2 go ahead. Runtime tests use their own environment, not the project's.
