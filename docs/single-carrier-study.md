# Single-carrier modes: study and prototype (#555)

> TLDR (simulation only, 2026-12-28): single-carrier modes with a turbo receiver net 1.5 to 2.9 times the best OFDM or
> FSK mode at equal peak power on AWGN, MPG, MPP and MPD, from 0 dB PEP up (nvis-d: up to 5.8 times). The gain lasts down
> to about -4 dB, where FSK takes over.
> 16 modes: 12 in 2400 Hz (259 to 8056 bps) and 4 in 2800 Hz (to 9517 bps), where w48-256l-r5/8 nets 6538. A 2800 Hz mode
> is there only if it beats every narrower one, and below about 2400 bps none does.
> They lose in two cases: 10 Hz of Doppler (hilat-m) leaves them 250 bps, and a CW carrier 20 dB down holds them near
> 5 kbps. Behind an ordinary SSB filter the 2400 Hz modes are the better ones from 24 dB up.
> They are a prototype: Python only, off by default, unknown to the ARQ, on air three times.

The code is `data2g/singlecarrier.py`, whose docstring has the design. The study is `scripts/single_carrier_study.py`.

## The modes

Two bands, alike but for the pulse:

| Band | Modes | Symbols/s | Roll-off | Span |
|---|---|---:|---:|---|
| s24 | sc24-* | 2133 | 0.125 | 300 to 2700 Hz |
| s28 | sc28-* | 2500 | 0.12 | 125 to 2925 Hz |

- Each band opens with its own front, two that 1.0 reserved (`front.FAMILY` 4 and 5): a 1.0 station hears an unknown
  front. Then 32 known symbols, a header, and 224 data symbols and 32 known ones in turn. No cyclic prefix, no pilots.
- The header holds the mode, up to 64 codewords and a version. It is sent again 8 data blocks on in bursts longer than
  that. In 56 QPSK bursts a cell (2500 Bd, 2 to 16 dB PEP, AWGN, MPG, MPP, MPD, nvis-d) none was misread. At 6 dB and up at
  most 1 of 56 was missed, front included; the worst was 4, on MPG at 2 dB.
- The LDPC codes are the ones the project has. r1/12 is r1/6 with each codeword sent twice, half a burst apart.
- 4 points are QPSK and 8 are 8-PSK: learning them moved the points by 1% and gained nothing clear. 16 and up are learned
  through the clipper (`scripts/single_carrier_constellation.py`).
- The clipper holds QPSK near 2 dB peak over average, 64 points at 3.7. w48 is at 7.4.

## Against the OFDM and FSK modes

End to end: `receiver.receive_any` finds the burst and reads its header. SNR is PEP in 2500 Hz, the displayed scale.
40 fades a cell (seeds 740000-740039, the same in every arm), CFO up to 50 Hz, clocks 10 ppm apart. Bursts up to 4 s, FSK
up to 10 s or two codewords (the ARQ allows it 24 s, which would net a little more). w48 has ACE and the full neural
channel estimator (163e09a, not yet in master). Rate is codewords read over air time; no arm pays for control words.

Best single carrier of either band / best 2400 Hz one / best OFDM or FSK mode, bps:

| PEP dB | awgn | mpg | mpp | mpd | nvis-d |
|---:|---:|---:|---:|---:|---:|
| -6 | 45 / 45 / 164 | 71 / 71 / 82 | 45 / 45 / 93 | 0 / 0 / 86 | 52 / 52 / 71 |
| -4 | 252 / 252 / 164 | 110 / 110 / 110 | 175 / 175 / 121 | 129 / 129 / 121 | 155 / 155 / 95 |
| -2 | 491 / 491 / 236 | 194 / 194 / 134 | 239 / 239 / 157 | 239 / 239 / 141 | 233 / 233 / 120 |
| 0 | 776 / 776 / 380 | 310 / 310 / 161 | 491 / 491 / 230 | 404 / 404 / 203 | 453 / 453 / 180 |
| 2 | 1044 / 1044 / 573 | 496 / 496 / 219 | 757 / 757 / 336 | 621 / 621 / 292 | 718 / 718 / 218 |
| 4 | 1579 / 1579 / 798 | 600 / 600 / 275 | 1018 / 1018 / 483 | 965 / 965 / 411 | 991 / 991 / 368 |
| 6 | 2401 / 2401 / 823 | 868 / 868 / 395 | 1421 / 1421 / 732 | 1263 / 1263 / 535 | 1408 / 1408 / 456 |
| 8 | 2764 / 2764 / 1255 | 1080 / 1080 / 535 | 1680 / 1680 / 802 | 1579 / 1579 / 777 | 1539 / 1539 / 666 |
| 10 | 3797 / 3214 / 1857 | 1500 / 1500 / 683 | 2340 / 2340 / 1174 | 2280 / 2280 / 1029 | 2340 / 2340 / 753 |
| 12 | 5063 / 4017 / 2107 | 1920 / 1920 / 885 | 3038 / 2893 / 1570 | 2491 / 2491 / 1308 | 3117 / 2796 / 841 |
| 16 | 5737 / 5737 / 3420 | 3323 / 2812 / 1503 | 4304 / 4017 / 2388 | 3797 / 3488 / 2056 | 4193 / 3805 / 1249 |
| 20 | 7242 / 7242 / 4550 | 3911 / 3911 / 2363 | 4763 / 4763 / 3163 | 4763 / 4763 / 2719 | 4763 / 4763 / 1418 |
| 24 | 9517 / 8056 / 5876 | 5347 / 4800 / 3225 | 6952 / 6156 / 4426 | 7094 / 6000 / 3879 | 6952 / 6065 / 1477 |
| 28 | 9517 / 8056 / 6538 | 6595 / 6156 / 4301 | 9021 / 7855 / 5208 | 7415 / 7242 / 5011 | 9240 / 7834 / 1584 |
| 32 | 9517 / 8056 / 6538 | 8803 / 7452 / 5368 | 9517 / 8056 / 6390 | 9497 / 8056 / 5189 | 9517 / 8056 / 1673 |

Points at 10% / 1% codeword loss, dB PEP. "-" was not reached in the range tried, "≤" is that range's lowest SNR. 1% of 40
fades is coarse. sc28-16-r2/3 was tried only to 18 dB here; its case rests on the second run below.

| Mode | Net bps | awgn | mpg | mpp | mpd | nvis-d |
|---|---:|---:|---:|---:|---:|---:|
| sc24-4-r1/12 | 259 | -4.8 / -1.4 | 1.6 / - | -2.4 / -1.1 | -2.3 / -1.1 | -2.0 / 0.6 |
| sc24-4-r1/6 | 517 | -2.5 / -1.2 | 5.0 / 8.6 | -0.6 / 0.8 | 0.3 / 1.1 | 0.3 / 4.6 |
| sc24-4-r1/4 | 776 | -1.3 / -0.7 | 6.5 / 8.8 | 1.0 / 2.6 | 2.3 / 3.1 | 1.7 / 4.6 |
| sc24-4-r1/3 | 1044 | 0.6 / 1.3 | 8.0 / 10.6 | 2.9 / 4.6 | 3.7 / 4.9 | 3.4 / 4.8 |
| sc24-4-r1/2 | 1579 | 2.7 / 3.3 | 11.2 / 14.6 | 6.0 / 8.6 | 6.3 / 7.1 | 6.1 / 8.6 |
| sc24-8-r1/2 | 2401 | 4.7 / 5.3 | 13.4 / 16.8 | 8.9 / 10.6 | 9.5 / 10.8 | 9.0 / 10.6 |
| sc24-8-r2/3 | 3214 | 8.1 / 9.1 | 16.9 / - | 12.0 / 14.6 | 12.3 / 13.1 | 12.3 / 14.6 |
| sc24-16-r2/3 | 4228 | 11.5 / 12.8 | 19.6 / - | 15.4 / 18.6 | 16.6 / 18.6 | 16.0 / 17.0 |
| sc24-16-r3/4 | 4763 | ≤14.0 / ≤14.0 | 21.5 / 26.6 | 17.2 / 18.8 | 18.1 / 19.0 | 17.4 / 18.8 |
| sc24-32-r3/4 | 6000 | 15.5 / 18.9 | 25.4 / 30.6 | 20.9 / 22.6 | 22.0 / 23.0 | 20.9 / 22.6 |
| sc24-64-r3/4 | 7242 | 18.7 / 19.3 | 29.2 / - | 24.5 / 26.6 | 26.0 / 27.0 | 24.5 / 26.6 |
| sc24-64-r5/6 | 8056 | 20.9 / 21.7 | 31.4 / - | 26.8 / 28.6 | 28.6 / 30.6 | 26.7 / 28.6 |
| sc28-8-r2/3 | 3797 | 8.7 / 9.3 | 16.9 / - | 12.7 / 14.6 | 13.3 / 14.8 | 12.6 / 14.6 |
| sc28-16-r2/3 | 5063 | 10.7 / 11.3 | - / - | 16.5 / - | 17.3 / - | 16.6 / - |
| sc28-32-r3/4 | 7130 | 16.6 / 17.3 | 25.5 / 30.6 | 21.8 / 24.6 | 22.4 / 23.6 | 21.3 / 24.6 |
| sc28-64-r5/6 | 9517 | 21.4 / 22.7 | 31.4 / - | 27.3 / 30.6 | 28.6 / 30.4 | 26.7 / 28.6 |
| w48-16qam-r1/3 | 1688 | 8.7 / 9.3 | 16.5 / 20.6 | 11.7 / 14.6 | 12.7 / 14.6 | - / - |
| w48-16qam-r2/3 | 3420 | 14.7 / 15.3 | 23.6 / 28.6 | 19.7 / 20.9 | 21.1 / 23.4 | - / - |
| w48-64l-r2/3 | 5213 | 20.7 / 21.3 | 29.5 / - | 25.1 / 27.3 | 27.1 / 31.0 | - / - |
| w48-256l-r5/8 | 6538 | 24.9 / 25.8 | 33.8 / - | 30.3 / 32.5 | - / - | - / - |

### Which modes are in

A narrower mode may be dominated by a wider one. A wider mode needs a definite advantage, and near-clones go. The measure:
how much more SNR the other allowed modes need for the same net rate, averaged over the rates from 1/1.5 of the mode's
top to its top. (Its largest value at one rate passes everything: any extra step fills some of a 2 to 3 dB staircase.)

What all the 2800 Hz modes tried are worth over everything narrower, average dB:

| Net rate | awgn | mpg | mpp | mpd | nvis-d |
|---|---:|---:|---:|---:|---:|
| 600 to 1200 bps | 0.9 | 0.4 | 0.5 | 0.3 | 0.6 |
| 1200 to 2400 bps | 0.7 | 0.8 | 0.6 | 0.5 | 0.5 |
| 2400 to 4800 bps | 1.2 | 1.5 | 1.4 | 1.3 | 1.6 |
| 4800 to 7900 bps | 2.0 | 3.1 | 2.3 | 2.7 | 2.5 |

- 2800 Hz, 1 dB on some channel asked: 8-r2/3, 16-r2/3, 32-r3/4 and 64-r5/6 are in. A second run (760000-760039, modes
  over 1600 bps) agreed on these and put 16-r3/4 out (0.6 dB). It gave 4-r2/3 1.25 dB on nvis-d against 0.35 in the
  first run (0.85 with the fades pooled), so that one is out on a close call.
- 2400 Hz, 0.5 dB asked: only 4-r2/3 is out, a near-clone of 8-r1/2.
- Tried and dropped: 4-r3/4 (8-r1/2 has its rate), 16-r1/2 (8-r2/3 has), r1/24 (ties FSK at -6 dB at best), and 2-PSK r1/6,
  which nets 97 bps on MPP at -4 dB where QPSK r1/12, the same rate, nets 209.
- 2000 Bd with roll-off 0.2 against 2133 in 2400 Hz, through an SSB filter (32 fades, 750000): 2000 needs 0.4 dB less on average
  at 10% loss and is 7% slower, which is worth about 0.7 dB. Close.

## With a real station's faults

MPP, 24 fades (720000-720023), best net rate, 2800 Hz modes / 2400 Hz modes / w48:

| PEP dB | PA | 2.4 kHz filter | CW tone |
|---:|---:|---:|---:|
| 20 | 5063 / 4565 / 2821 | 5063 / 4763 / 2878 | 4404 / 3700 / 2479 |
| 24 | 6595 / 6000 / 3888 | 5644 / 6000 / 4050 | 5063 / 4052 / 3888 |
| 28 | 7130 / 7242 / 5213 | 7130 / 7754 / 5213 | 5063 / 4168 / 4550 |
| 32 | 9352 / 8056 / 5876 | 7130 / 8056 / 6043 | 5063 / 4466 / 5213 |

- PA: a Rapp amplifier (p = 2.2) driven so that full scale is its saturation, 1.4 dB of compression at the peak. This is
  the model #554 asks for, in the study only.
- Filter: 6 dB down at 300 and 2700 Hz, as an ordinary SSB filter. The 2800 Hz modes want a rig that passes 125 to 2925 Hz.
- CW tone: a steady carrier 20 dB under full scale, between 600 and 2400 Hz. This is a weak spot. w48 drops the carriers
  it hits, and a single carrier has none to drop, so it gains nothing from more SNR. The receiver would need a notch or a
  coloured-noise model.
- Sound card clocks 50 ppm apart cost nothing (measured on the first 2800 Hz modes).

Fast fading, hilat-m (3 ms, 10 Hz), 24 fades, 2400 Hz modes to 8-r2/3 / the best OFDM or FSK mode tried:

| PEP dB | 4 | 10 | 16 | 22 | 28 |
|---|---:|---:|---:|---:|---:|
| bps | 183 / 374 | 194 / 823 | 248 / 1688 | 237 / 2554 | 243 / 2554 |

32 known symbols each 120 ms are too few to follow it. A station needs the OFDM modes for such a path.

## On the air

Three recordings, 2026-12-28, two on 40 m over about 70 km and one on 80 m (`scripts/single_carrier_air.py`): one burst a
mode in each of three rounds, each round weaker than the last, all modes at one peak. w48 is decoded with its decision-directed refinement but
not the neural estimator, which this branch lacks. The fastest that read, net bps:

| Recording | Round | Single carrier | w48 |
|---|---|---|---|
| 1, 40 m, audio, receiver AGC | 0 dB | sc24-32-r3/4, 6000 | w48-64l-r2/3, 5213 |
| | -10 dB | sc28-16-r2/3, 5063 | w48-qpsk-r1/2, 1255 |
| | -20 dB | sc24-8-r1/2, 2401 | w48-qpsk-r1/3, 823 |
| 2, 40 m, I/Q | first | sc24-64-r5/6, 8056 | w48-64l-r2/3, 5213 |
| | second | sc28-64-r5/6, 9517 | w48-64l-r3/4, 5341 (10 of 11) |
| | third | sc24-32-r3/4, 6000 | w48-16qam-r2/3, 3420 |
| 3, 80 m, I/Q | first | sc24-64-r5/6, 8056 | w48-64l-r7/12, 4550 |
| | second | sc24-16-r3/4, 4763 | w48-16qam-r1/2, 2554 |
| | third | sc28-16-r2/3, 5063 (sc24: 16-r2/3, 4228) | w48-qpsk-r1/2, 1255 |

- Every burst's header was read, 216 of 216. It is still one burst a cell, on a fading path.
- The path in recording 2, by the receiver's channel estimates: a second echo 1.6 to 2.1 ms after the main path, 5 to 22 dB
  under it, and the total power moving 4 to 14 dB within a 4 s burst. The delay is what a second hop off an F layer near
  290 km would give.
- The path in recording 3 was weaker and steadier: the total power moved 1 to 4 dB within a burst in the first two rounds
  (2 to 8 in the third), the spread picked was mostly 0.15 or 0.5 Hz, and a second echo came 1.4 to 1.6 ms after the main
  path. (Measured on bursts that read, as in recording 2.)
- The median signal over noise in 400 to 2600 Hz, single-carrier / w48 bursts: recording 2, 26 / 26, 23 / 20, 19 / 15 dB;
  recording 3, 19 / 17, 13 / 8, 8 / 5 dB. At one peak a single carrier sends more average power, which is part of the
  difference; fading is the rest.
- The spread the receiver picks (1.2 Hz on nearly every burst of recording 2) is one of six it tries, so it is coarse.

## What the receiver needs

Processor seconds to decode a 4 s burst, one thread of a desktop CPU, mean over the fades on MPP. Decoding starts once the
burst is in, so this is all turnaround:

- 0.5 to 0.9 where nearly every burst reads.
- 2 to 5 near the mode's 10% point.
- 5 to 10 where most fail, as those run every pass.

What mattered, by paired ablation on MPP and MPD (16 to 22 fades, seeds 700000 and 710000, codeword failure):

- Discounting the decoder's feedback by the factor that best explains the equalizer's own estimate (`trust`), with one
  expectation-propagation step a pass: 0.23 to 0.05 for 64 points on MPP at 26 dB, 0.18 to 0 for 16 at 19 dB.
- Re-estimating the channel from the decoded symbols. Without it, 0.86 against 0.19 on MPD.
- Weighing the Doppler spread again on every pass: 0.24 to 0.06 on MPD.
- No gain: rebuilding the clipper's distortion and cancelling it, and three expectation-propagation steps, which did
  worse than one.

## Not done, in the order it matters

1. More on the air: repeats, longer paths. The comparisons above are simulated fading and white noise.
2. The ARQ: soft combining across resends, control words, recommendation codes, the gear shifter's outcome model, the
   2800 Hz cap. Its bursts are often shorter than 4 s, and these modes' fixed costs weigh more there.
3. Reception is of whole bursts (`receive_any`); the streaming receiver does not know the modes.
4. Decoding while the burst arrives. The first pass (channel from the words, equalizer) is per block and could be done
   by the burst's end; on a strong path it is the only pass. Later passes need every codeword, as each is spread over the
   whole burst: `codes.spread`'s `group` would let them run by windows, for some time diversity. The equalizer is over 80% of
   the time and its blocks are independent, so it also splits over cores. A failing burst needs an early stop besides.
5. A CW carrier, and fast fading.
6. A native port. A protocol bump is due when the modes are first sent.
