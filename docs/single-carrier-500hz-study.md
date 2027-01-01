# Single-carrier modes for the 500 Hz cap: the go/no-go study

> TLDR: pass. Every pass condition of stage 1 of [single-carrier-500hz-proposal.md](single-carrier-500hz-proposal.md) is met.
> - Against the `n10` mode of about the same rate, at 10% codeword loss and equal peak power, `sc5` needs 4.1 dB less on MPD, 3.0 on MPP,
>   2.4 on MPG and 2.1 on AWGN, and is 5% faster. One codeword alone: 3.5, 3.0, 2.4 and 2.1.
> - No `sc5` false lock in the hour each of noise and of `n10` bursts. Ten hours turned up two, both by the search for bursts without a
>   front, in `n10` data the receiver was not locked on. The hour's two other false locks are of 2400 and 2800 Hz modes, and master makes the same two.
> - The front can be dropped from `sc5-4-r1/2` up, at a cost of 0.7 dB at most and mostly none.
> - Simulation only. Nothing here says what a real path does. Sessions: `docs/arq.md` §8. A Pi: "On a Raspberry Pi", at the end.

## Written down before the measurement

- Final seeds, used for nothing before: 990000 to 990199 (5 codewords), 991000 to 991199 (1 codeword), 992000 to 992063 (faults),
  993000 on (false locks). Tuning used 980000 to 985999.
- The limits are the proposal's, word for word. How they are read, where the words leave room:
  - "The six pairs from 200 to 990 bps" are `sc5-4-r1/3`, `4-r1/2`, `8-r1/2`, `8-r2/3`, `16-r2/3` and `16-r3/4`, against `n10-qpsk-r1/3`,
    `qpsk-r1/2`, `qpsk-r3/4`, `16qam-r1/2`, `16qam-r2/3` and `16qam-r3/4`. 5 codewords a burst, both with their fronts.
  - "Bursts of one codeword gain at least 1 dB" is the mean over the same pairs, both with their fronts. Without fronts is given beside it.
  - "`sc24` loses more than 0.2 dB from the shared code": measured by comparing its bursts and decodes with master's.
- The grid is `scripts/single_carrier_500.py`'s: 200 fades a point on MPG, MPP and MPD, 100 on AWGN and `nvis-d`, 1 dB steps about each mode's
  expected 10% point.

## The limits

Pass needs all of these:

| Condition | Limit | Measured | Met |
|---|---:|---:|---|
| Mean gap of the six pairs, MPP | 2 dB | 2.99 +- 0.06 | yes |
| ... MPD | 2 dB | 4.11 +- 0.13 | yes |
| ... MPG | 1.5 dB | 2.38 +- 0.15 | yes |
| ... AWGN | 1.5 dB | 2.09 +- 0.03 | yes |
| No pair more than 0.5 dB behind, MPP and MPD | -0.5 dB | the least is +2.3, on MPP | yes |
| One codeword a burst, MPP | 1 dB | 3.01 +- 0.17 | yes |
| ... MPD | 1 dB | 3.50 +- 0.15 | yes |

Any of these stops it:

| Condition | Measured | Met |
|---|---|---|
| The mean under 1 dB on MPP, MPD or MPG | 2.38 at the least | no |
| `sc24` loses more than 0.2 dB from the shared code | nothing: 240 `sc24` and `sc28` bursts and their decodes are bit for bit master's | no |
| A false lock in an hour of noise | none | no |
| A false lock in an hour of `n10` bursts | none of an `sc5` mode; two of others, below | no, as read here, and with some luck |

- The +- is one standard error over the fades (bootstrap, paired). It does not cover what the simulator leaves out.
- Luck: ten hours gave two `sc5` locks, so an hour would show one about one time in five. A higher gate stops both ("False locks" below).
- The two others: `sc24-4-r1/12` and `sc28-64-r5/6`, header scores 0.131 and 0.134 against a floor of 0.12. Master's receiver, given the same audio, makes
  both. The limit's words do not say whose locks count. They are read here as the new modes'. A higher floor for a lock by both header copies is worth an issue of
  its own.

## The final measurement

`scripts/single_carrier_500.py` at 8c453e9, 2026-12-29. `n10` in the native core, the `lite` estimator, decision-directed passes unlimited; `n4` and FSK native. SNR
is PEP in 2500 Hz.

SNR at 10% codeword loss, 5 codewords a burst. "-": not reached in the range tried (for `n10` on `nvis-d`, by 28 dB).

| Mode | Net bps | awgn | mpg | mpp | mpd | nvis-d |
|---|---:|---:|---:|---:|---:|---:|
| fsk8r50-r1/2 | 64 | <= -12 | -5.8 | -9.6 | -8.6 | -6.7 |
| n4-qpsk-r1/3 | 84 | -8.2 | -0.8 | -3.6 | -2.1 | -1.5 |
| sc5-4-r1/5 | 120 | -8.9 | -1.1 | -5.9 | -6.5 | -5.5 |
| n10-qpsk-r1/5 | 114 | -6.7 | 1.1 | -3.2 | -1.8 | -0.9 |
| sc5-4-r1/3 | 209 | -6.6 | 0.5 | -4.2 | -4.3 | -3.8 |
| n10-qpsk-r1/3 | 199 | -4.4 | 2.7 | -1.4 | -0.4 | 2.0 |
| sc5-4-r1/2 | 313 | -4.4 | 3.2 | -1.6 | -1.6 | -1.5 |
| n10-qpsk-r1/2 | 299 | -2.0 | 5.6 | 1.4 | 2.2 | 5.8 |
| sc5-8-r1/2 | 466 | -1.3 | 6.3 | 2.0 | 2.1 | 2.2 |
| n10-qpsk-r3/4 | 448 | 1.2 | 11.0 | 6.8 | 7.6 | 20.4 |
| sc5-8-r2/3 | 632 | 1.5 | 10.0 | 5.3 | 5.3 | 5.5 |
| n10-16qam-r1/2 | 602 | 3.3 | 11.5 | 7.8 | 8.6 | - |
| sc5-16-r2/3 | 852 | 4.8 | 13.6 | 9.2 | 9.3 | 9.4 |
| n10-16qam-r2/3 | 811 | 6.5 | 15.5 | 11.5 | 13.2 | - |
| sc5-16-r3/4 | 961 | 6.4 | 16.2 | 11.1 | 11.5 | 11.5 |
| n10-16qam-r3/4 | 915 | 8.3 | 17.8 | 13.8 | 15.9 | - |
| sc5-32-r3/4 | 1207 | 10.1 | 19.4 | 15.2 | 15.8 | 18.2 |
| sc5-64-r3/4 | 1452 | 13.7 | 23.0 | 18.8 | 20.4 | - |
| n10-64l-r3/4 | 1383 | 14.4 | 24.1 | 20.3 | - | - |
| sc5-64-r5/6 | 1614 | 17.1 | 28.9 | 22.4 | 29.4 | - |
| n10-256l-r3/4 | 1851 | 21.5 | 31.0 | 29.4 | - | - |

The gap by pair, dB:

| Channel | 4-r1/3 | 4-r1/2 | 8-r1/2 | 8-r2/3 | 16-r2/3 | 16-r3/4 | Mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| awgn | 2.2 | 2.5 | 2.5 | 1.9 | 1.7 | 1.9 | 2.09 |
| mpg | 2.1 | 2.4 | 4.7 | 1.5 | 1.9 | 1.6 | 2.38 |
| mpp | 2.8 | 3.0 | 4.7 | 2.4 | 2.3 | 2.7 | 2.99 |
| mpd | 3.9 | 3.8 | 5.4 | 3.3 | 3.9 | 4.4 | 4.11 |

- `8-r1/2`'s pair is the widest on fading because QPSK r3/4 is a weak code there. Without it the means are 2.0, 1.9, 2.6 and 3.9.

Best net rate, `sc5` / the best of the others in the table, bps:

| PEP dB | awgn | mpg | mpp | mpd | nvis-d |
|---:|---:|---:|---:|---:|---:|
| -8 | 119 / 78 | 0 / 47 | 65 / 67 | 48 / 63 | 0 / 32 |
| -6 | 206 / 113 | 78 / 57 | 107 / 69 | 114 / 69 | 102 / 63 |
| -4 | 307 / 194 | 132 / 74 | 193 / 92 | 196 / 69 | 184 / 68 |
| 0 | 466 / 299 | 236 / 156 | 310 / 196 | 313 / 185 | 310 / 132 |
| 4 | 632 / 602 | 362 / 248 | 466 / 299 | 466 / 292 | 462 / 241 |
| 8 | 961 / 811 | 518 / 439 | 632 / 559 | 632 / 455 | 632 / 281 |
| 12 | 1195 / 915 | 725 / 601 | 943 / 779 | 920 / 584 | 909 / 284 |
| 16 | 1452 / 1383 | 928 / 758 | 1172 / 912 | 1110 / 833 | 975 / 390 |
| 20 | 1533 / 1383 | 1130 / 1011 | 1403 / 1151 | 1294 / 887 | 1154 / 400 |
| 24 | 1543 / 1851 | 1354 / 1238 | 1521 / 1379 | 1404 / 917 | 1223 / 407 |
| 28 | 1543 / 1851 | 1433 / 1451 | 1561 / 1482 | 1427 / 1040 | 1282 / 418 |
| 32 | 1543 / 1851 | 1493 / 1725 | 1561 / 1766 | 1459 / 1054 | 1281 / 418 |
| Mean ratio, -6 to 20 | 1.29 | 1.34 | 1.44 | 1.63 | 2.49 |

- Past the highest SNR a mode was tried at, it keeps the loss it had there, so the top rows understate a little.
- 0 on `mpg` and `nvis-d` at -8 dB: not tried that low.

### One codeword a burst, and the fronts

10% points, dB PEP. "bare": without the front, as a session sends them. `n10` is then found by its band search, `sc5` by its opening words and header
near a CFO 2 Hz (standard deviation) off.

| Mode | Seconds, with / bare | mpg | mpp | mpd | nvis-d |
|---|---:|---:|---:|---:|---:|
| sc5-4-r1/3 | 2.26 | 1.3 | -3.2 | -3.0 | -2.9 |
| n10-qpsk-r1/3 | 2.28 / 1.96 | 3.3 / 3.2 | 0.1 / -0.1 | 0.3 / 0.8 | 3.0 / 3.0 |
| sc5-4-r1/2 | 2.26 / 1.94 | 3.4 / 3.7 | -0.4 / -0.3 | -0.4 / 0.3 | -0.7 / -0.3 |
| n10-qpsk-r1/2 | 2.28 / 1.96 | 6.1 / 6.1 | 2.2 / 2.3 | 2.7 / 3.0 | 5.5 / 5.0 |
| sc5-8-r1/2 | 2.19 / 1.87 | 7.0 / 7.1 | 3.1 / 3.1 | 3.2 / 3.3 | 3.2 / 3.2 |
| n10-qpsk-r3/4 | 2.28 / 1.96 | 10.7 / 10.7 | 7.8 / 7.8 | 8.2 / 8.5 | - / 24.0 |
| sc5-8-r2/3 | 2.26 / 1.94 | 9.7 / 10.0 | 6.4 / 6.4 | 6.4 / 6.3 | 6.3 / 6.6 |
| n10-16qam-r1/2 | 2.28 / 1.96 | 11.7 / 11.7 | 8.5 / 8.5 | 9.4 / 9.6 | - / - |
| sc5-16-r2/3 | 2.26 / 1.94 | 13.2 / 13.2 | 10.0 / 10.0 | 10.3 / 10.3 | 9.9 / 10.0 |
| n10-16qam-r2/3 | 2.28 / 1.96 | 15.1 / 15.1 | 12.8 / 12.8 | 13.2 / 13.4 | - / - |
| sc5-16-r3/4 | 2.26 / 1.94 | 15.1 / 15.1 | 12.5 / 12.4 | 12.4 / 12.5 | 13.2 / 12.6 |
| n10-16qam-r3/4 | 2.28 / 1.96 | 17.2 / 17.2 | 14.9 / 14.9 | 16.1 / 16.1 | - / - |

Mean gaps, dB:

| | awgn | mpg | mpp | mpd |
|---|---:|---:|---:|---:|
| Both with fronts (the limit's), six pairs | 2.10 | 2.39 | 3.01 | 3.50 |
| Both bare, the five pairs from 4-r1/2 up | 2.17 | 2.35 | 2.97 | 3.56 |
| `sc5` with its front, `n10` bare, six pairs | 2.10 | 2.38 | 2.99 | 3.74 |

Can `sc5` drop its front? Yes, from `sc5-4-r1/2` up, as `sc24` does:

- Sensitivity: within 0.3 dB on every mode and channel but `4-r1/2` on MPD, 0.7 dB.
- `4-r1/5` and `4-r1/3` keep it. On tuning seeds the first lost about half its bursts bare at its limit, the second 5 to 10%.
- Time: a one-codeword burst is then 1.94 s, `n10`'s bare 1.96. With its front it would be 0.3 s the longer.
- False locks: this search made the only two `sc5` ones, 0.2 an hour in `n10` data nobody was locked on, none in ten hours as in a session.
  Raise its gate on the header's score from 0.25 to 0.30 before it is used.
- Cost: 79 glances at the header a second of noise, each a transform of 0.5 ms on a CM4 by `sc24`'s timing (64 ms for 130). That is about 4% of a core, only in a session, in place of `sc24`'s
  search. An estimate. Measured later in C++: 13% ("On a Raspberry Pi").
- One weakness, `sc24`'s too: the header's second copy looks like an opening. A burst whose opening was missed is taken to start there, and its codewords are
  lost. Sending the second copy with its sign turned would tell them apart and might save the burst. It is a format change, so it has to be decided before 1.1.0.
  Done since: "The header's second copy" below.


### A station's faults

MPP, 64 fades, seeds 992000 on, 5 codewords. 10% points, dB PEP, `sc5` / `n10`:

| Pair | PA | 500 Hz filter | Steady carrier | Keyed carrier |
|---|---:|---:|---:|---:|
| 4-r1/3 | -3.2 / 0.0 | -3.1 / -0.7 | -4.0 / -1.1 | -4.2 / -1.1 |
| 4-r1/2 | -0.8 / 2.3 | -1.0 / 2.2 | -1.5 / 1.8 | -1.6 / 1.6 |
| 8-r1/2 | 3.0 / 7.6 | 3.2 / 10.6 | 2.3 / 12.1 | 2.4 / 16.8 |
| 8-r2/3 | 6.3 / 9.0 | 6.1 / 10.3 | 6.1 / 18.0 | 6.1 / - |
| 16-r2/3 | 10.1 / 13.1 | 10.2 / 17.3 | 10.2 / - | 11.2 / - |
| 16-r3/4 | 12.7 / 15.2 | 12.3 / - | 12.9 / - | 14.8 / - |
| 32-r3/4 | 17.1 | 16.9 | 18.2 | - |
| 64-r3/4 | 20.6 / 21.6 | 20.4 / - | - / - | - / - |
| 64-r5/6 | 25.6 / 31.6 | 24.9 / - | - / - | - / - |

- PA: the 2400 Hz study's amplifier. The mean gap is 3.1 dB.
- Filter: 6 dB down at 1250 and 1750 Hz, on what is received, noise included. `n10` loses its outer carriers to it; `sc5` 1 dB.
- Carriers: 20 dB under full scale, between 1300 and 1700 Hz, keyed at 20 wpm in the last column. `sc5`'s 64-point modes do not survive one:
  a steady one leaves `64-r3/4` 20% loss at 28 dB, a keyed one 83%. `n10`'s own 64-point mode loses 62% and 47%.

### Fast fading, outside the limits

Two paths 3 ms apart, codeword loss at 18 dB, %, 40 fades (seeds 986000 on, run after the design was frozen):

| Doppler | sc5 4-r1/3, 4-r1/2, 8-r1/2, 8-r2/3, 16-r3/4 | n10 qpsk-r1/3, r1/2, r3/4, 16qam-r1/2, r2/3 |
|---|---|---|
| 3 Hz | 0, 0, 0, 0, 0 | 0, 0, 9, 17, 41 |
| 4 Hz | 0, 0, 0, 0, 76 | 0, 0, 3, 14, 30 |
| 6 Hz | 18, 28, 90, 100, 100 | 0, 5, 32, 49, 96 |
| 10 Hz (hilat-m) | 100, 100, 100, 100, 100 | 7, 14, 100, 100, 100 |

The outcome model has to leave `sc5` between 4 and 6 Hz. This is the largest risk of stage 3.

### False locks

Streamed through `receiver.Receiver` in Python, seeds 993000 on, fronts and opening words searched for all the while.

| Audio | Hours | `sc5` locks | Others' |
|---|---:|---:|---:|
| Noise | 10 | 0 | 0 |
| `n10` bursts, not looked for | 10 | 2 | 10 |
| `n10` bursts, as in a session | 10 | 0 | 1 |

- The first hour of each is the limit's measurement: 0, 0 and 0 `sc5` locks; 0, 2 and 1 others. The other nine were added after it.
- The two are `sc5-32-r3/4` and `sc5-8-r1/2`, both by their words, header scores 0.27 and 0.28 against a gate of 0.25. On fresh tuning seeds (987000 on, 200 bursts of
  one codeword in each of eight cells) a gate of 0.30 loses 0 to 2% more bursts at the modes' limits. The frozen design was left as it was.
- The others are 10 `sc24` and `sc28` locks and 1, all by a front and a header score of 0.13 to 0.22, which master's gates allow.

- The bursts are sent without fronts, each through its own fade at 5 to 30 dB PEP. "Not looked for": the receiver never locks on them, so all their data go past the word
  search. "As in a session": it does.

## The design

The study ran behind a switch, `DATA2G_SC500`, in Python alone. Since then the band `s5` and its ten modes are in `data2g/singlecarrier.py`
and its C++ for good, and in the ARQ's tables; a session picks them once the installed outcome model knows them.
A band's lengths are fields of `singlecarrier.Band` now, with the wide bands' as defaults.

| | sc24 | sc5 |
|---|---:|---:|
| Symbols/s, roll-off | 2133, 0.125 | 444.4, 0.125 |
| Span | 300 to 2700 Hz | 1250 to 1750 Hz |
| Known word, data block | 32, 224 | 8, 40 |
| Header, second copy after | 96, 8 blocks | 96, 11 blocks |
| Equalizer's frame past a data block | the word, 32 | 32 |
| Channel taps past the first and last delay with energy | 6 half symbols | 3 |
| Least noise | none | what the receive filter passes beside the band |
| CFOs the header is read at | 1 | 7, over +-4.5 Hz |

## What changed from the rough screen, and why

- The noise estimate. Unknown symbols lie on nearly all of an 8-symbol word's samples, so the fit to the words took the noise to be 10 to 20 dB
  too low. The equalizer then trusted itself too much. That was the 64-point modes' loss floor, and it cost the slower modes too.
  - The receive filter is 60 Hz wider than the band either side. The noise there, on the quieter side, is now the least it can be (`Rx._skirts`).
- The channel's taps reach less far past the paths found.
- The screen counted what neighbouring blocks leak into a frame as noise. With the noise right that did nothing, so it is gone. The
  longer frame is what matters.
- The header has 96 symbols, not 48, and is read at seven CFOs.
- Bursts without a front are found (below).

Ablation, codeword loss, % (80 bursts a cell of 5 codewords, seeds 985000 on):

| | 64-r5/6 awgn 17 | 64-r3/4 mpp 18 | 64-r3/4 mpd 19 | 16-r3/4 mpd 11 | 16-r3/4 mpp 11 | 4-r1/2 mpd -2 | 8-r2/3 mpp 4 | 8-r2/3 mpd 4 | 8-r2/3 nvis-d 5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| As frozen | 10 | 17 | 26 | 16 | 13 | 19 | 42 | 51 | 17 |
| The word alone as guard | 69 | 97 | 100 | 98 | 72 | 68 | 84 | 98 | 95 |
| No floor under the noise | 12 | 21 | 44 | 27 | 18 | 34 | 50 | 71 | 24 |

Tried on tuning seeds and not taken:

- 400 symbols/s at roll-off 0.25 (80 bursts a cell, ten cells, seeds 982100 on). It needs about 1.1 dB less for 11% less rate. 421 at 0.19: 0.65 dB for 6%.
  On this ladder 10% of rate is worth about 1.2 dB, so the three tie. 444 stays: its bursts are the shortest. Choosing 400 would have raised the
  gaps below by 1 dB without carrying more.
- 48 data symbols between words: 3% more rate, and more loss at the bottom (4-r1/2 on MPD at -2 dB: 20% against 13). 56: worse again. 36: no better.
- A 48-symbol header: 0.1 s shorter, but 26% against 13 lost in that same cell.

## Checks

- `pytest tests`, plain and with `--native`, the switch off and on: all pass (3096, 3080, 3120 and 3104).
- 240 bursts of all sixteen wide modes on five paths: audio, LLRs, decodes, locks and word searches equal master's bit for bit.

## Which modes stay

All ten, by the measure of [single-carrier-study.md](single-carrier-study.md), which asks 0.5 dB on some channel: how much more SNR the other
modes, `n10` included, need for the same net rate, averaged over the rates from 1/1.5 of the mode's top to its top. From the final grid,
5 codewords a burst and 1.5 s of turnaround, dB:

| Mode | awgn | mpg | mpp | mpd | nvis-d |
|---|---:|---:|---:|---:|---:|
| 4-r1/5 | 0.8 | 0.0 | 0.8 | 1.5 | 0.7 |
| 4-r1/3 | 1.9 | 0.1 | 1.6 | 2.0 | 1.4 |
| 4-r1/2 | 2.4 | 0.4 | 2.4 | 2.8 | 2.5 |
| 8-r1/2 | 2.4 | 0.4 | 2.4 | 2.5 | 2.2 |
| 8-r2/3 | 1.7 | 0.5 | 2.0 | 2.5 | 2.4 |
| 16-r2/3 | 1.0 | 0.4 | 1.1 | 1.3 | 1.0 |
| 16-r3/4 | 0.8 | 0.1 | 0.9 | 1.1 | 1.1 |
| 32-r3/4 | 1.6 | 0.6 | 1.4 | 1.8 | 1.1 |
| 64-r3/4 | 0.6 | 1.1 | 0.9 | 2.1 | 0.2 |
| 64-r5/6 | 0.6 | 0.0 | 0.8 | 0.4 | 0.1 |

## Not settled

- Anything on air.
- Whether 400 symbols/s would serve better where range counts for more than rate. It ties here.
- `64-r5/6` beats `n10-256l-r3/4` on AWGN, MPG and MPP in dB but tops out 13% slower, so the `n10` mode stays.
- The MPG figures rest on 200 fades, near enough one draw a burst. The pairing helps; the simulator's fades are still the only ones used.

## The header's second copy, its sign turned

After the frozen run. `Band.pair_hdr` is 0.30 for `sc5` from here on. In the tables, "before" is a second copy like the first, "now"
a turned one from which the burst's start is found.

- The sign alone is not enough for `sc5`: its words are 16 symbols of 112, so a turned copy still scores 0.51 as an opening. The
  search tries both signs and takes the better.
- `scripts/single_carrier_copy.py` (removed since, in 200dcc3), seeds 994000 on, 5 codewords, `sc5-4-r1/2`, `8-r2/3` and `16-r3/4` on awgn, mpg, mpp and mpd:

| Bursts | SNR about the mode's 10% point | Opening missed | Codewords decoded of those, before | Now |
|---|---:|---:|---:|---:|
| As sent | -3 dB | 46 of 960 | 0 of 230 | 11 |
| As sent | 0 | 13 of 960 | 0 of 65 | 60 |
| First 0.3 s not heard | 0 | 180 of 180 | 0 of 900 | 775 |
| First 0.3 s not heard | +4 dB | 180 of 180 | 0 of 900 | 900 |

- False locks by the words now: none in 10 h of noise, none in 10 h of `n10` bursts the receiver was not looking for.

### Both copies' scores added, and the slow modes without their fronts

`scripts/single_carrier_combine.py`, 240 bursts a row (4 channels, seeds 996000 on). Bursts not found, %:

| Mode, codewords | SNR about its 10% point | Opening alone | Either copy | Or both added |
|---|---:|---:|---:|---:|
| sc24-4-r1/12, 1 | 0 | 41.7 | 19.2 | 8.8 |
| sc24-4-r1/6, 2 | 0 | 15.4 | 3.7 | 2.9 |
| sc24-4-r1/4, 1 | 0 | 5.0 | 0.4 | 0.0 |
| sc24-4-r1/3, 1 | 0 | 2.5 | 0.0 | 0.0 |
| sc5-4-r1/5, 3 | 0 | 15.0 | 4.2 | 2.9 |
| sc5-4-r1/3, 3 | 0 | 14.6 | 2.9 | 2.5 |

- Adding them helps `sc24-4-r1/12`. For the rest, either copy finds nearly all that both do.
- The added score's gates were fitted to 0.2 h of noise and OFDM on the same data: a first look, not a confirmed rate.

## On a Raspberry Pi

2026-12-30: Compute Module 4 Rev 1.1 at 1.5 GHz (no throttling), generic aarch64 build of d481b40, as a session hears a burst: 0.1 s feeds, band and
word searches on, no fronts unless said, a 1 s budget for passes. MPP. Best of 4, two rounds, which agree within 3% (7% on the unreadable bursts). Harness: the one of
`docs/single-carrier-study.md` ("As a session hears them").

| Burst | After its end, 4 threads (the default) | 1 thread |
|---|---:|---:|
| 1 codeword, 1.9 s, read | 1 to 2 ms | |
| 7 to 11 codewords, 10 to 15 s, 4 dB over the mode's 10% limit | 11 to 45 ms | 11 to 45 ms |
| the same, `64-r5/6` (1 or 2 passes) | 260 to 370 ms | 525 to 740 ms |
| 10 s about 1 dB under the limit, every codeword read in 1 to 3 passes | 142 to 352 ms | 309 to 825 ms |
| 10 to 15 s, `64-r3/4` 1 dB under, codewords left unread | 975 to 1338 ms | 1075 to 1146 ms |

- A 10 s `sc24` burst about 1 dB under its limit took 135 to 185 ms in the same run, with no pass.
- A pass that has begun is finished, so an unreadable burst runs up to 0.34 s past the budget. `sc24` can run 0.4 s past it.
- One thread got fewer passes into the budget: 9 of 11 codewords of the 15 s `64-r5/6` burst for 11, none of the 15 s `64-r3/4` one for 10.

| Listening, % of one core of four | Noise | `n10` data it is not locked on |
|---|---:|---:|
| Fronts only | 3 | 8 |
| and OFDM bands without fronts (a session) | 29 | 47 |
| and `sc24` words | 29 | 47 |
| and `sc5` words, in place of `sc24`'s | 42 | 56 |

- So the word search costs 13% of a core on noise, for `sc24`'s 0.5%. The longest feed goes from 165 to 208 ms on noise, and is 340 ms with or without it on
  `n10` data.
- A burst whose opening is missed is still read. The search then took 1.9 s over the 11.8 s of audio for 0.7 s, and its longest feed 286 ms.
- The search runs in a session with single carrier on and fronts dropped, and in a monitor: "With no CFO known" below. Its cost here is from before that.

## With no CFO known

2026-12-31. A monitor follows sessions it is not in, so it looks for `sc24` and `sc5` bursts without fronts over +-150 Hz (`Receiver.words_wide`), not near a peer's
CFO. The words are scored about 13 CFOs, 24 Hz apart. Each place keeps its best, and only the best places have their headers read, as in the search near one CFO.

`scripts/single_carrier_wide.py miss --n 400`, seeds 1010000 on, one codeword at the mode's 10% point. Bursts missed, %, CFO known to 2 Hz / not known:

| Mode | awgn | mpg | mpp | mpd |
|---|---:|---:|---:|---:|
| sc24-4-r1/4 | 0.0 / 0.0 | 2.0 / 2.0 | 1.0 / 1.2 | 1.2 / 1.0 |
| sc24-4-r1/2 | 0.0 / 0.0 | 0.5 / 1.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| sc24-8-r2/3 | 0.0 / 0.5 | 0.0 / 0.0 | 0.2 / 0.2 | 0.2 / 0.0 |
| sc24-32-r3/4 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| sc5-4-r1/2 | 0.2 / 0.0 | 3.0 / 3.5 | 0.8 / 2.2 | 1.0 / 7.5 |
| sc5-8-r2/3 | 0.0 / 0.0 | 0.5 / 0.2 | 0.0 / 0.0 | 0.2 / 0.2 |
| sc5-16-r3/4 | 0.2 / 0.0 | 0.2 / 0.0 | 0.2 / 0.0 | 0.0 / 0.0 |
| sc5-64-r3/4 | 0.2 / 0.0 | 0.2 / 0.0 | 0.2 / 0.0 | 0.0 / 0.0 |

False locks (`false --hours 5`, seeds 1020000 on, through the C++ receiver): none in 5 h of noise, none in 5 h of OFDM bursts it also looks for. 5 h of the same
bursts not looked for, as another modem's signals are, gave four by the words (header scores 0.25 to 0.31, just over their gates) and one by a front.

Listening on the same CM4, build and harness as above, % of one core of four:

| | Noise | `n10` data it is not locked on |
|---|---:|---:|
| Fronts only | 3 | 8 |
| and OFDM bands without fronts | 28 | 47 |
| and `sc5` words near one CFO (a session) | 36 | 52 |
| and both bands' words at any CFO (a monitor that follows others' sessions) | 66 | 68 |

- The longest feed of 100 ms of audio is 262 ms on noise and 512 ms on `n10` data.
- The search near one CFO took 42% and 56% before: the C++ now filters a place's audio once for all the CFOs it is read at.

- The tables are from before the header moved to gray-qam4 (#648). Run again after it (`miss --n 200`, `false --hours 2`), nothing changed beyond chance.

## The receiver took its own known words for a carrier

2026-12-31. `without_lines` takes steady carriers out of a burst before anything else. The 8 known symbols that come every 48 are a comb of
steady lines themselves. In 8 to 26% of strong `sc5` bursts one passed for a carrier, and 5 Hz went with it: 1% of the band, for `sc24`'s 0.2%.
Some bursts lost every codeword at any SNR, the same data each time. Carriers are now looked for between the words only.

| Bursts lost whole, no fading (native, 800 each, before -> after) | |
|---|---:|
| `sc5-64-r5/6`, 2 codewords, 26 dB PEP | 22 -> 0 |
| `sc5-64-r5/6`, 7 codewords, 26 dB | 13 -> 0 |
| `sc5-64-r3/4`, 2 codewords, 24 dB | 8 -> 0 |

- Real carriers, 14 to 30 dB under full scale (160 bursts a cell, `sc5-16-r3/4`, `sc5-64-r3/4`, `sc24-16-r3/4`, AWGN and MPP): taken out as before or
  better. One cell of 18 reads worse, 42% of codewords lost for 40%, within its noise.
- 500 Hz sessions (`loss_study`, 12 paired seeds 41000+ x 600 s, PEP 5, `lite`): +4.1% over 14 cells. nvis-d 20 +14% (SE 2), mpp 20 +8% (1), mpp 10
  +7% (2), mpg 20 +6% (1), awgn 18 +6% (1). None loses more than its error.

## 256 points

2026-12-31. `sc5-256-r3/4` and `sc5-256-r5/6`: measured with `sc24`'s, in [single-carrier-study.md](single-carrier-study.md#256-points).
