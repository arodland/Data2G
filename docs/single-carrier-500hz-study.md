# Single-carrier modes for the 500 Hz cap: the go/no-go study

> Stage 1 of [single-carrier-500hz-proposal.md](single-carrier-500hz-proposal.md). The design below is frozen and the final measurement has not
> been run yet.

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
