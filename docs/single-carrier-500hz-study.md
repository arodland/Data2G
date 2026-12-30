# Single-carrier modes for the 500 Hz cap: the go/no-go study

> Stage 1 of [single-carrier-500hz-proposal.md](single-carrier-500hz-proposal.md). The design is frozen at 8c453e9; its final measurement is
> still running, and the results go in when it is done.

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

## The design

`DATA2G_SC500=1` adds the band `s5` and ten modes to `data2g/singlecarrier.py`. Off, they do not exist. Python only, and not in the ARQ.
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
