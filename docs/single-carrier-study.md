# Single-carrier modes: study and prototype (#555)

> TLDR (simulation only, 2026-12-28): single-carrier modes with a turbo receiver net 1.5 to 2.9 times the best OFDM or
> FSK mode at equal peak power on AWGN, MPG, MPP and MPD, from 0 dB PEP up (nvis-d: up to 5.8 times). The gain lasts down
> to about -4 dB, where FSK takes over.
> 16 modes: 12 in 2400 Hz (259 to 8056 bps) and 4 in 2800 Hz (to 9517 bps), where w48-256l-r5/8 nets 6538. A 2800 Hz mode
> is there only if it beats every narrower one, and below about 2400 bps none does.
> They lose where the Doppler spread is 10 Hz (hilat-m: 250 bps). A steady carrier in the band is taken out; one keyed in
> Morse still stops the fastest mode. Behind an ordinary SSB filter the 2400 Hz modes are the better ones from 24 dB up.
> They are on by default (`--single-carrier`), on air four times, once in an ARQ session. The ARQ uses the 2400 Hz
> ones between two stations that have them on, as the outcome model says ([arq.md](arq.md) §8).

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

## Without its front

A session's receiver can ask its peer to leave the fronts off (`CAP_NOFRONT`, 0.32 s a burst). A single-carrier burst opens
with a known word, its header and the word again, so it can be found by those: the two are 60 ms apart, all later ones 120 or
more (but the last two, if the last data block is as long as a header, so other candidates are tried too).
`singlecarrier.find_words` looks near the CFO of the peer's last burst. `scripts/single_carrier_frontless.py`, paired: the
same burst, fades and noise.

Bursts missed, %, with the front / by the words (100 a cell, seeds 863000+; 862000+ for the first row):

| Mode | PEP dB | awgn | mpg | mpp | mpd | nvis-d |
|---|---:|---:|---:|---:|---:|---:|
| sc24-4-r1/3, 1 codeword | 3 | 0 / 0 | 1 / 3 | 0 / 4 | 0 / 4 | 0 / 10 |
| sc24-4-r1/2, 1 codeword | 6 | 0 / 0 | 1 / 1 | 0 / 5 | 0 / 0 | 0 / 8 |
| sc24-4-r1/2, 1 codeword | 12 | 0 / 0 | 0 / 0 | 0 / 1 | 0 / 1 | 0 / 1 |
| sc24-8-r2/3, 1 codeword | 10 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| sc24-8-r2/3, 3 codewords | 10 | 0 / 0 | 1 / 1 | 0 / 0 | 0 / 2 | 0 / 0 |
| sc24-32-r3/4, 1 or 3 codewords | 20 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

- The four slowest modes kept their front then; two of them do now (below). `sc24-4-r1/2` needs 7 to 9 dB on fading paths, so 6 dB is under where it is used.
- Two hours each of noise and of OFDM bursts at 30 dB gave no false lock.

### The header's second copy, its sign turned (2026-12)

The second copy of the header, with a word either side, used to look like an opening. A burst whose opening was missed was
taken to start there, and nothing of it decoded. The second copy now goes out with its sign turned. The search tells the two
apart, and from a second copy it knows where the burst began, `COPY` symbols (1.02 s) earlier, even if the receiver was still
transmitting then.

`scripts/single_carrier_copy.py` (removed since, in 200dcc3), seeds 994000 on, the same payload, path and noise in each arm,
bursts of 8 to 14 codewords without fronts; `sc24-4-r1/2`, `8-r2/3` and `16-r3/4` on awgn, mpg, mpp and mpd:

| Bursts | SNR about the mode's 10% point | Opening missed | Codewords decoded of those, before | Now |
|---|---:|---:|---:|---:|
| As sent | -3 dB | 9 of 960 | 0 of 72 | 24 |
| As sent | 0 | 3 of 960 | 0 of 24 | 24 |
| First 0.3 s not heard | 0 | 180 of 180 | 0 of 2040 | 1664 |
| First 0.3 s not heard | +4 dB | 180 of 180 | 0 of 2040 | 2018 |

- No burst found by its opening before is missed now.
- Passing a second copy by, instead of using it, is worse: 27 of the 360 cut bursts then gave a lock on something else.
- False locks: none in 9.8 hours of noise or 9.8 of OFDM bursts, before or now.
- Only bursts of more than `COPY_AT` data blocks have a second copy.

With that, `sc24-4-r1/4` and `sc24-4-r1/3` go without their fronts too: 0.32 s less of a one-codeword burst's 1.53. Every burst of
theirs has a second copy. Bursts missed, %, with the front / without (`scripts/single_carrier_frontless.py`, seeds 997000 on, 400
a cell):

| Mode, codewords | SNR about its 10% point | awgn | mpg | mpp | mpd | nvis-d |
|---|---:|---:|---:|---:|---:|---:|
| 4-r1/4, 1 | 0 | 0.0 / 0.0 | 1.5 / 2.0 | 0.0 / 2.0 | 0.7 / 2.0 | 0.0 / 4.5 |
| 4-r1/4, 3 | 0 | 0.0 / 0.0 | 1.2 / 2.5 | 0.2 / 2.7 | 0.2 / 2.5 | 1.0 / 5.5 |
| 4-r1/3, 1 | 0 | 0.0 / 0.0 | 1.2 / 1.0 | 0.0 / 0.2 | 0.0 / 0.2 | 0.0 / 0.5 |
| 4-r1/3, 3 | 0 | 0.0 / 0.0 | 0.7 / 2.0 | 0.2 / 0.2 | 0.0 / 0.0 | 0.0 / 1.2 |
| 4-r1/4, 1 | +3 dB | 0.0 / 0.0 | 1.2 / 0.5 | 0.0 / 0.0 | 0.0 / 1.0 | 0.0 / 0.5 |
| 4-r1/4, 3 | +3 dB | 0.0 / 0.0 | 0.5 / 0.7 | 0.0 / 0.2 | 0.0 / 0.2 | 0.0 / 1.5 |
| 4-r1/3, 1 | +3 dB | 0.0 / 0.0 | 0.2 / 0.2 | 0.0 / 0.2 | 0.0 / 0.0 | 0.0 / 0.0 |
| 4-r1/3, 3 | +3 dB | 0.0 / 0.0 | 0.0 / 0.2 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |

- 3 of the 16000 were taken for something else.
- A missed burst costs a timeout and its own time again, 6 to 9 s. At 2% more missed that is under 0.2 s a burst. On nvis-d at
  its limit `4-r1/4` about breaks even.
- False locks with the two let in: none in 9.8 hours of noise or 9.8 of OFDM bursts.
- The nvis-d SNRs are mpd's 10% points.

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
- CW tone: a steady carrier 20 dB under full scale, between 600 and 2400 Hz. The table is from before the receiver took
  steady carriers out (`without_lines`), when it was noise on every symbol. Now (native, 16 fades from 720000, codewords read
  with no carrier / a steady one / one keyed at 20 wpm, each 20 dB under full scale):

  | Mode | Channel | PEP dB | Clean / steady / keyed |
  |---|---|---:|---:|
  | sc24-8-r2/3 | mpp | 12 | 81 / 81 / 78% |
  | sc24-16-r3/4 | mpp | 16 | 43 / 31 / 19% |
  | sc24-16-r3/4 | mpp | 20 | 100 / 100 / 98% |
  | sc24-64-r5/6 | mpp | 28 | 99 / 84 / 0% |
  | sc24-64-r5/6 | mpd | 28, 32 | 89 / 39 / 0%, 100 / 88 / 5% |
  | w48-64l-r1/2 | mpp | 20 | 60 / 35 / 39% |

  The carrier is found in each chunk's spectrum, followed over 0.4 s and subtracted, which takes about 5 Hz of the burst
  with it. Up to four. A keyed one is wider than that: only the top mode still minds.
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

The native decoder (`native/core/singlecarrier`) on a Raspberry Pi Compute Module 4 Rev 1.1 at 1.4 to 1.5 GHz, best of 4, MPP
(MPD for 8 points), milliseconds by threads (a Pi's default is 4, `pool::default_threads`):

| Burst | First look, in all: 1 / 2 / 4 | Its longest feed (4 threads) | A pass more: 1 / 2 / 4 | LDPC, all codewords: 1 / 2 / 4 |
|---|---|---|---|---|
| sc24-4-r1/2, 3.6 s | 230 / 162 / 136 | 60 | 177 / 131 / 109 | 80 / 53 / 27 |
| sc24-16-r3/4, 3.6 s | 191 / 136 / 118 | 52 | 134 / 95 / 78 | 159 / 80 / 55 |
| sc24-16-r3/4, 10.8 s | 528 / 381 / 362 | 36 | 524 / 310 / 237 | 530 / 266 / 149 |
| sc24-64-r3/4, 10.8 s | 570 / 409 / 366 | 38 | 655 / 396 / 278 | 794 / 399 / 221 |
| sc24-8-r2/3, 10.8 s | 688 / 488 / 419 | 44 | 737 / 455 / 306 | 398 / 213 / 111 |

- The first look is made while the burst arrives and takes 5 to 7% of one core. The header is 64 ms on one thread, once.
- What is left for after the burst is LDPC, then passes, each with LDPC again for the codewords that failed. At worst that is
  0.4 to 0.5 s a pass for a 10.8 s burst on four threads (0.6 to 0.8 s on two), so a 1 s budget holds one or two. A 3.6 s
  burst's holds six.
- The first of those passes sets its sections up and takes up to a quarter longer than the later ones, which the table has.
- A desktop core takes 12 to 61 ms a pass for bursts of 5 to 15 s.

As a session hears them (2026-12-29, Compute Module 4 at 1.3 to 1.5 GHz, 0.1 s feeds, steady carriers searched for, band and word
searches on, a 1 s budget for passes; MPP, MPD for the clean 8-point burst; every codeword read):

| Burst | After its end, 4 threads (the default) | 1 thread |
|---|---:|---:|
| 1 codeword, sc24-16-r2/3 and sc24-64-r3/4 | 6 to 9 ms | |
| 10 s, 3 to 5 dB over the mode's 10% limit | 52 to 136 ms | 128 ms (sc24-64-r3/4) |
| 10 s about 1 dB under it, read by the first look | 52 to 228 ms | 66 to 182 ms |
| 10 s about 1 dB under it, one pass more | 547 to 674 ms | 960 to 1444 ms |

- A pass that has begun is finished, so one thread can run 0.4 s past the budget.
- Listening in a session takes 26.3% of a core with the band searches and 27.1% with the search for words too. Outside one,
  1.9%.

Its decodes against Python's, on the same audio near each mode's limit: 89.4% of codewords against 89.3% (30 cells, 4
fades, 8 s, seeds 880000), 88.3 against 88.6 (10 fades, 5 s, seeds 890000, +-0.2), and 84.1 for both on sc24-16-r3/4 alone
(7 cells, 60 fades, 5 s, seeds 900000).

The equalizer first written, a matrix inverse a block, came to some 14,000 million operations a pass (`equalize_dense`, kept
as the reference). A data block and the word after it are a cyclic frame of 256 symbols, so FFTs do it, in 100 to 120 million
for a 4 s burst. The channel fit's cost grew with the square of the burst's length. Passes past the first take `SECTION` (32)
data blocks at a time now: on 12 s bursts 92.7% of codewords against 92.9 (30 cells, 5 fades, seeds 870000).

Against the first decoder, on the same audio near each mode's limit (30 cells, 14 fades, seeds 810000): 87.7% of codewords
read against 89.4%, 83.0 against 86.6 on MPD.

SNR at 10% loss, dB PEP, by the passes allowed (24 fades, seeds 800000, 2 to 3 dB steps):

| Mode | Path | 1 | 2 | 3 | 4 | 6 | 10 |
|---|---|---|---|---|---|---|---|
| sc24-4-r1/2 | MPP | 6.2 | 6.1 | 6.1 | 6.1 | 6.1 | 6.1 |
| sc24-4-r1/2 | MPD | 6.0 | 5.4 | 5.2 | 5.0 | 4.6 | 4.6 |
| sc24-8-r2/3 | MPP | 12.9 | 12.3 | 12.3 | 12.3 | 12.3 | 12.3 |
| sc24-8-r2/3 | MPD | 12.9 | 12.5 | 12.4 | 12.1 | 11.4 | 10.6 |
| sc24-16-r3/4 | MPP | 19.1 | 18.0 | 17.9 | 17.8 | 17.6 | 17.6 |
| sc24-16-r3/4 | MPD | 20.4 | 19.2 | 18.3 | 17.8 | 17.8 | 17.1 |
| sc24-64-r3/4 | MPP | 27.1 | 26.6 | 25.3 | 24.9 | 24.8 | 24.8 |
| sc24-64-r3/4 | MPD | - | 30.7 | 29.4 | 28.0 | 26.4 | 24.5 |
| sc28-64-r5/6 | MPP | 32.3 | 29.9 | 28.9 | 28.4 | 28.2 | 27.9 |
| sc28-64-r5/6 | MPD | - | - | - | 34.4 | 30.1 | 28.5 |

On MPG two passes are within 0.2 dB of ten. `decode`'s `budget_s` is the limit, as DD's is: the first pass always, another
only if one as long as the last fits.

Codewords dealt over windows (commit c2f0cca, `WINDOW_S`; since removed), against the whole burst: 4 s bursts,
40 fades, seeds 780000, SNR at 10% loss on MPP and MPD. 2 s windows cost 0.3 to 0.9 dB, 1 s windows 0.9 to 2.0. Not taken:
the first pass can run during the burst without them. Longer bursts were not measured.

## Reception as a burst arrives

`receiver.Receiver` takes the modes when its `Accept.single_s` (the longest burst, s) says so; the ARQ's does not yet.

- The lock: a front, then the header's first copy if it scores `HDR_SURE`, else both. In 432 bursts at their modes' limits (seeds
  830000) no header read wrong. Noise and OFDM data scored up to 0.23 on one copy.
- The lock measures the front again. A stream's search step can end on the front's rising edge and place it there, about 50
  samples early and up to 6 Hz off: 4 of 250 start positions, now none.
- The first look runs `CHUNK` (8) data blocks at a time, about 0.9 s, on the known words from 8 blocks before to one after
  (`Turbo.first`). Against the same pass over the whole burst: 88.6% of codewords read either way (30 cells, 8 fades, seeds
  820000).
- A burst whose known words have not been there for `Receiver.RELEASE_S` (3 s) is let go.
- `arq.phy.ModemRx` runs the later passes when a slot fails, within its budget, and combines resends.
- The native receiver and `ModemRx` do the same. On 120 bursts and a resend of each (10 cells, seeds 910000) they read
  41.2% and 56.2% of codewords, Python's 41.6% and 55.9% (paired standard error 0.4%).
- On a Compute Module 4 (Rev 1.1), the native receiver fed 0.1 s at a time: the first look at a burst takes 5-8% of its
  length in one thread, 3-5% in four, and at worst 154 ms (92 in four) of one feed. After the last feed, a 10.8 s burst that needs no
  extra pass is decoded in 57-74 ms, one that needs one in 0.5-0.8 s with four threads (1.1-1.5 in one).

What mattered, by paired ablation on MPP and MPD (16 to 22 fades, seeds 700000 and 710000, codeword failure):

- Discounting the decoder's feedback by the factor that best explains the equalizer's own estimate (`trust`), with one
  expectation-propagation step a pass: 0.23 to 0.05 for 64 points on MPP at 26 dB, 0.18 to 0 for 16 at 19 dB.
- Re-estimating the channel from the decoded symbols. Without it, 0.86 against 0.19 on MPD.
- Weighing the Doppler spread again on every pass: 0.24 to 0.06 on MPD.
- Each symbol's own variance in the equalizer. One for the block, the usual FFT form, lost most of what reads on MPD.
- No gain: rebuilding the clipper's distortion and cancelling it, and three expectation-propagation steps, which did
  worse than one.

## Not done, in the order it matters

1. More on the air: repeats, longer paths. The comparisons above are simulated fading and white noise.
2. The gear shifter's outcome model. Until it knows these modes, the ARQ picks them on steady paths alone. Its bursts are
   often shorter than 4 s, and these modes' fixed costs weigh more there. The 2800 Hz modes have no cap or codes.
3. A CW carrier, and fast fading.

## The limiter, looked at again

2026-12-31. The headrooms from 16 points up were learned with the constellations, at one SNR on AWGN and for `sc28`. Swept since for each
`sc24` and `sc5` mode but `sc24-4-r1/12`: headroom, passes, over-clipping and the limiter's filter, by bit-metric information at equal peak power,
steady and Rayleigh.

- At the same width no setting beats the shipped one by more than about 0.1 dB, but for `64-r5/6`. It had `64-r3/4`'s 3.3 dB, and now has 4.0.
- A filter 12% wider gains 0.3 to 0.45 dB on most modes and makes the signal 11% wider (`sc5` 490 to 540 Hz). Not taken.

`64-r5/6` at 4.0 dB against 3.3, PEP needed for 10% codeword loss, 4 codewords (native, 120 bursts a point on AWGN, 400 fading; positive is less):

| | AWGN | MPP | MPG |
|---|---:|---:|---:|
| sc24 | +0.36 (0.03) | +0.40 (0.10) | +0.30 (0.15) |
| sc5 | +0.46 (0.05) | +0.67 (0.08) | +0.79 (0.18) |

- The receiver had 3.3 dB's clip constants for these, so an older one gains as much. 1.0 dB more was level with 0.7, 1.4 worse.
- Sessions on strong paths gain nothing measurable (24 cells, 12 paired seeds 41000+ x 600 s: +0.2% at 500 Hz, 0.0% at 2400): they are cells where
  the mode had signal to spare.

## 256 points

2026-12-31. `256-r3/4` and `256-r5/6` go past `64-r5/6`, for `sc24` and `sc5`. Within the data `sc24` carries 11.1 and 12.3 kbps for 9.2,
`sc5` 2.2 and 2.4 for 1.8.

10% codeword loss, dB PEP (standard error), 4 codewords a burst, native, 60 bursts a point on AWGN and 160 shared fades elsewhere. "-": not reached
by 38 dB (`sc24`) or 34 (`sc5`). "<": under the range tried.

| Mode | AWGN | MPG | MPA | MPP | MPD | NVIS-D |
|---|---:|---:|---:|---:|---:|---:|
| sc24-64-r5/6 | 20.8 (0.1) | 30.8 (0.7) | 29.2 (0.4) | 28.6 (0.3) | 28.5 (0.3) | 28.8 (0.4) |
| sc24-256-r5/8, not kept | 20.7 (0.1) | 30.6 (0.6) | 29.8 (0.4) | 28.8 (0.4) | 30.4 (0.6) | 29.8 (0.8) |
| sc24-256-r3/4 | 24.5 (0.1) | 35.1 (0.8) | 33.5 (0.5) | 32.8 (0.3) | - | - |
| sc24-256-r5/6 | 26.7 (0.1) | 37.8 (0.5) | 36.6 (0.6) | 36.8 (0.6) | - | - |
| w48-256l-r5/8 | 24.4 (0.1) | 31.5 (0.5) | 31.4 (0.6) | 31.1 (0.4) | - | - |
| sc5-64-r5/6 | 14.4 (0.1) | 24.9 (0.6) | < | < | 24.3 (0.8) | < |
| sc5-256-r3/4 | 18.0 (0.1) | 28.2 (0.7) | 26.6 (0.3) | 24.8 (0.2) | - | - |
| sc5-256-r5/6 | 20.3 (0.1) | 31.2 (0.8) | 29.5 (0.4) | 29.0 (0.5) | - | - |
| n10-256l-r3/4 | 21.5 (0.1) | 31.1 (0.8) | - | 31.7 (1.0) | - | - |

- `256-r5/8` carries what `64-r5/6` does at the same SNR, and loses 1 to 2 dB on fast fading. Left out as a near-clone.
- `sc5-256-r3/4` is 6% faster than `n10-256l-r3/4` and needs 3 to 7 dB less.
- Constellations: learned through the clipper (`scripts/single_carrier_constellation.py 8 25.5` and `8 28.5`), 6.24 to 6.48 and 6.85 to 7.23 bits a
  symbol. Starting from `c256-w48-r58` ends in the same place (within 0.01).
- The headroom learned with them, 4.5 and 4.9 dB, is the best of three on AWGN: 0.7 less costs 0.2 to 1.0 dB and 0.7 more up to 0.4. Fading does not tell
  it from 0.7 more.
- Trained for 24 to 30.5 dB instead, the sets come out within 0.2 dB on AWGN and within the error on MPP (300 fades).
- A 10 s burst on MPP: 79 ms for the first look and 120 ms a pass, for `64-r5/6`'s 57 and 77 (one desktop core).

### 256 points on a Raspberry Pi

2026-12-31, Compute Module 4, 1.5 GHz, 4 threads, the bursts fed as they arrive, a 1 s budget. Decode time after the burst's end, on MPP at 4 dB over
the 10% point ("read") and 1 dB under it ("hard"), two fades each for the hard ones, 10 s bursts:

| | read, before -> now | hard, before -> now |
|---|---:|---:|
| sc24-64-r5/6 | 177 -> 177 ms | 551, 1030 -> 504, 783 ms |
| sc24-256-r3/4 | 1160 -> 1088 ms | 1069, 1345 -> 829, 1017 ms |
| sc24-256-r5/6 | 668 -> 638 ms | 2586, 2985 -> 1877, 2279 ms (nothing reads) |
| sc5-256-r3/4 | 227 -> 194 ms | 575, 730 -> 502, 632 ms |
| sc5-256-r5/6 | 617 -> 541 ms | 1187, 519 -> 1024, 462 ms |

- 15 s bursts: 1469 ms at most (`sc24-256-r5/6`), from 1690. On AWGN 209 ms at most. While a burst arrives: 4% of a core at most.
- The peer waits its `t_turn` (1 s) and 2.5 s more for the reply's header, so all of these are in time. They use up most of the second in which a reply is
  keyed at once.
- Before: after a pass the codewords were decoded one at a time, on one core, as they were asked for. They are decoded at once now (`ModemRx::decode_ahead`),
  with the same results.
- The first pass of a burst has no earlier one to tell how long it takes. It is now given up after its first decodes if it would end more than 0.7 s past
  the budget (`SINGLE_LATE_S`). With 4 threads none of these bursts met that. With one thread, slow bursts end at about 2 s for 2.4 to 4.4, and some codewords that
  read before are sent again.
- Most of the time is the LDPC decoder on codewords that fail, and the channel fit. The demapper, four times the points, is 3 to 7%.
