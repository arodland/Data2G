# Single-carrier top modes: study and prototype (#555)

> TLDR (simulation only, 2026-12-27): four single-carrier modes in 2800 Hz, with a turbo receiver, net 1.36 to 1.79
> times w48's best mode at equal peak power, from 18 dB PEP up on AWGN, MPG, MPS, MPP and MPD. The fastest nets
> 8923 bps where w48-256l-r5/8 nets 6538. In fading they need 7 to 9 dB less at equal rate (10% points). #555's gate
> was 1 dB, and they pass it with its amplifier model too.
> They lose in two cases: 10 Hz of Doppler (hilat-m) stops them outright, and a CW carrier 20 dB down holds them near
> 5 kbps. An ordinary SSB filter cuts the gain to 1.3 to 1.5 times.
> They are a prototype: Python only, off by default, unknown to the ARQ, never on air.

The code is `data2g/singlecarrier.py`, whose docstring has the design. The study is `scripts/single_carrier_study.py`.

## The modes

| Mode | Net, 4 s burst | Body rate | Clip headroom | PEP over average |
|---|---:|---:|---:|---:|
| sc-16-r3/4 | 5313 bps | 6562 bps | 1.5 dB | 2.4 dB |
| sc-32-r3/4 | 6672 bps | 8203 bps | 2.6 dB | 3.2 dB |
| sc-64-r3/4 | 8021 bps | 9844 bps | 3.3 dB | 3.6 dB |
| sc-64-r5/6 | 8923 bps | 10938 bps | 3.3 dB | 3.7 dB |
| w48-256l-r5/8, for reference | 6538 bps | 8222 bps | | 7.4 dB |

- 2500 symbols/s, root raised cosine, roll-off 0.12: 2800 Hz in all, 125 to 2925 Hz.
- Measured on the audio as sent: 99% of the power in 2568 Hz, 2734 Hz wide at -26 dB, and the power outside
  2800 Hz 62 dB down.
- 32 known symbols, then 224 data symbols, repeated. No cyclic prefix and no pilots besides.
- The LDPC codes are the ones the project has. The constellations are learned through the clipper
  (`scripts/single_carrier_constellation.py`), worth 0.25 to 0.5 dB over the best classical set.
- The front, preamble and header are w48's. The header uses w48's one spare submode index, so a burst holds at most
  16 codewords. There is no header copy.

## Where the gain comes from

On AWGN, sc-32-r3/4 reaches 10% loss 8.3 dB below w48-256l-r5/8, at the same net rate:

- About 4.2 dB is peak power: 3.2 dB over average against 7.4.
- About 4 dB is symbols: 2187 data symbols/s against 1667 cells/s, so 3.75 bits a symbol do what took 5.

Part of the second is bandwidth: 2800 Hz against w48's 2400. A w48 widened to 56 carriers would win back about a sixth
in rate. This study did not try one.

## Against w48, clean

Both arms end to end: `receiver.receive_any` finds the burst and reads its header. SNR is PEP in 2500 Hz, the displayed
scale. Bursts up to 4 s, 40 fades a cell (seeds 720000-720039, the same in both arms, used for no tuning), CFO up to
50 Hz, clocks 10 ppm apart. w48 has ACE and the full neural channel estimator (163e09a, not yet in master).
Rate is the best mode's at that SNR, by codewords read over air time.

Single carrier / w48, bps:

| PEP dB | awgn | mpg | mps | mpp | mpd |
|---:|---:|---:|---:|---:|---:|
| 16 | 5313 / 3403 | 2524 / 1865 | 2125 / 1596 | 2258 / 2260 | 1120 / 2222 |
| 18 | 6672 / 3888 | 3719 / 2235 | 3321 / 2171 | 4251 / 2554 | 4365 / 2541 |
| 20 | 7967 / 4550 | 4384 / 2497 | 4251 / 2529 | 5313 / 3061 | 5313 / 2975 |
| 22 | 8760 / 5213 | 5048 / 3031 | 5181 / 3078 | 5838 / 3852 | 5505 / 3764 |
| 24 | 8923 / 5876 | 5505 / 3537 | 5505 / 3729 | 6672 / 4374 | 6672 / 4219 |
| 26 | 8923 / 6479 | 6339 / 4085 | 6505 / 4364 | 7383 / 4798 | 7602 / 4550 |
| 28 | 8923 / 6538 | 7118 / 4585 | 6964 / 4763 | 8030 / 5213 | 8021 / 5059 |
| 30 | 8923 / 6538 | 7821 / 4981 | 8021 / 5083 | 8923 / 5849 | 8923 / 5083 |
| 32 | 8923 / 6538 | 8578 / 5632 | 8476 / 5515 | 8923 / 6419 | 8923 / 5421 |
| 34 | 8923 / 6538 | 8699 / 6182 | 8923 / 6033 | 8923 / 6538 | 8923 / 5742 |

Points at 10% / 1% codeword loss, dB PEP. "-" is not reached by 34 dB. 1% of 40 fades is coarse.

| Mode | Net bps | awgn | mpg | mps | mpp | mpd |
|---|---:|---:|---:|---:|---:|---:|
| sc-16-r3/4 | 5313 | <16 / <16 | 20.9 / 24.6 | 20.7 / 22.6 | 18.3 / 19.1 | 18.2 / 22.6 |
| sc-32-r3/4 | 6672 | 16.7 / 17.3 | 24.9 / 28.6 | 24.6 / 26.6 | 22.1 / 23.0 | 22.2 / 23.1 |
| sc-64-r3/4 | 8021 | 18.9 / 19.8 | 28.3 / 32.6 | 28.1 / 29.1 | 25.6 / 26.9 | 25.5 / 26.8 |
| sc-64-r5/6 | 8923 | 21.1 / 22.4 | 30.6 / - | 30.9 / 32.8 | 28.0 / 29.0 | 28.2 / 29.1 |
| w48-16qam-r2/3 | 3420 | <16 / <16 | 22.5 / 26.6 | 22.0 / 24.3 | 20.0 / 21.0 | 20.2 / 21.6 |
| w48-64l-r7/12 | 4550 | 18.6 / 19.3 | 26.1 / 29.0 | 25.1 / - | 22.9 / 24.7 | 23.7 / 24.9 |
| w48-64l-r2/3 | 5213 | 20.7 / 21.3 | 28.4 / 31.3 | 27.8 / - | 25.7 / 26.9 | 26.6 / - |
| w48-64l-r3/4 | 5876 | 22.6 / 23.3 | 30.8 / - | 31.1 / - | 28.2 / 29.5 | 31.6 / - |
| w48-256l-r5/8 | 6538 | 25.0 / 26.0 | 32.7 / - | 33.4 / - | 30.4 / 32.4 | - / - |

## With a real station's faults

MPP, 24 fades, best mode's net rate, single carrier / w48:

| PEP dB | clean (40 fades) | PA | 2.4 kHz filter | CW tone | 50 ppm clocks |
|---:|---:|---:|---:|---:|---:|
| 20 | 5313 / 3061 | 4649 / 2821 | 4206 / 2878 | 3321 / 2479 | 5313 / 2964 |
| 24 | 6672 / 4374 | 5838 / 3888 | 5313 / 4050 | 4523 / 3888 | 6672 / 4223 |
| 28 | 8030 / 5213 | 7687 / 5213 | 6672 / 5213 | 4839 / 4550 | 8021 / 5213 |
| 32 | 8923 / 6419 | 8855 / 5876 | 7717 / 6043 | 4966 / 5213 | 8923 / 6266 |

- PA: a Rapp amplifier (p = 2.2) driven so that full scale is its saturation, 1.4 dB of compression at the peak. This is
  the model #554 asks for, in the study only.
- Filter: 6 dB down at 300 and 2700 Hz, as an ordinary SSB filter. The gain shrinks to 1.3 to 1.5 times. These modes want a rig
  that passes 125 to 2925 Hz.
- CW tone: a steady carrier 20 dB under full scale, between 600 and 2400 Hz. This is the weak spot. w48 drops the carriers it
  hits, and a single carrier has none to drop: it stays near 5 kbps, and w48 passes it at 32 dB. The receiver would need a notch
  or a coloured-noise model.

Long echoes and fast fading, 24 fades, single carrier / w48 (w48 modes up to 64l-r1/2 only):

| PEP dB | nvis-d (7 ms, 1 Hz) | hilat-m (3 ms, 10 Hz) |
|---:|---:|---:|
| 22 | 3336 / 1548 | 0 / 2554 |
| 28 | 4833 / 1548 | 0 / 2554 |
| 34 | 4461 / 1683 | 0 / 2554 |

At 10 Hz of Doppler they decode nothing: 32 known symbols each 102 ms are too few to follow it. The nvis-d row that falls
from 28 to 34 dB is unexplained: 24 fades are few, but the receiver may also stall there.

## What the receiver needs

Processor seconds to decode a 4 s burst, one thread of the study machine's desktop CPU, mean over the fades (they decode once
the burst is in, so this is all turnaround):

| Mode | MPP 32 dB | MPP 28 dB | MPP 24 dB | MPP 20 dB |
|---|---:|---:|---:|---:|
| sc-16-r3/4 | 0.7 | 0.7 | 0.6 | 0.7 |
| sc-32-r3/4 | 0.8 | 0.7 | 0.8 | 4.4 |
| sc-64-r3/4 | 0.9 | 0.9 | 5.1 | 7.7 |
| sc-64-r5/6 | 1.1 | 2.5 | 9.1 | - |

A burst that fails costs the most, as it runs every pass.

What mattered, by paired ablation on MPP and MPD (16 to 22 fades, seeds 700000 and 710000, codeword failure):

- Discounting the decoder's feedback by the factor that best explains the equalizer's own estimate (`trust`), with one
  expectation-propagation step a pass: 0.23 to 0.05 for 64 points on MPP at 26 dB, 0.18 to 0 for 16 at 19 dB.
- Re-estimating the channel from the decoded symbols. Without it, 0.86 against 0.19 on MPD.
- Weighing the Doppler spread again on every pass: 0.24 to 0.06 on MPD.
- No gain: rebuilding the clipper's distortion and cancelling it, and three expectation-propagation steps, which did
  worse than one.

## Not done, in the order it matters

1. On the air. Everything here is Watterson fading and white noise.
2. The ARQ: soft combining across resends, control words, recommendation codes, the gear shifter's outcome model.
3. A header of their own (a wire change and a protocol bump), with a copy, and room for more than 16 codewords.
4. Native port and CPU work.
5. Band plans and bandwidth caps: 2800 Hz is over the 2300 and 2400 Hz caps the ARQ has today.
6. Slower modes (r1/2, r2/3, 8 points): sc-16-r3/4 still leads at 18 dB, so the crossover is lower.
