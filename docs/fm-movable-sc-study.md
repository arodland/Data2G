# Single carrier on FM's movable bands: a feasibility study

> TLDR: feasible. On rural mobile paths it is worth 2.1 to 2.4 dB with flat radios (14 to 20% more speed); on static ones 0.1 to 1.5 dB (0 to 6%).
> Roll-off should be as small as the receiver stands. HF's receiver is the wrong one for FM: with one made for a fixed channel and noise that
> rises with frequency, the HF-type waveform does as well as it can. The same gain, and a little more, comes from sending the single carrier in
> movable OFDM's own cyclic blocks (SC-FDMA's waveform), at 30 to 45% of the computing and with nearly all of today's receiver kept.
> Simulation only.

Code: `scripts/fm_movable_sc_study.py`. Nothing here changes the modem. Seeds 81000 to 87015.

## What was compared

- **OFDM**: movable bands as they are ([fm-adaptive.md](fm-adaptive.md)), 40 ms symbols unless said.
- **HF-type**: `data2g.singlecarrier`'s waveform, root-raised-cosine pulses with a 32-symbol known word between data blocks, without its header. The band
  comes from the movable band's edges: the carrier at (low + top) / 2, the symbol rate (top - low) / (1 + roll-off) rounded down to 50 Bd.
  For 5% roll-off and 480-symbol blocks:

  | Band, Hz | Carrier, Hz | Symbol rate, Bd | Data symbols/s |
  |---|---:|---:|---:|
  | 450 to 2000 | 1225 | 1450 | 1359 |
  | 450 to 3150 | 1800 | 2550 | 2391 |
  | 300 to 3700 | 2000 | 3200 | 3000 |
  | 300 to 5650 | 2975 | 5050 | 4734 |
  | 300 to 6400 | 3350 | 5800 | 5438 |

- **Cyclic blocks**: movable OFDM's symbols, prefix and pilots, each data symbol's cells the Fourier transform of a block of constellation symbols.
- All have one-second interleaving windows, 2 s of data, clocks up to 60 ppm apart, and are given the burst's start. Every drive is set for 15 kHz
  occupied, 26 dB down; each arm then has its own best tilt and back-off at each CNR.
- Speeds are of codewords really decoded, at the best code for the CNR. dB is how much less CNR the same speeds need.

## Result

Against OFDM, fresh seeds, the same 14 codes in every arm, up to 3 decoder passes. Speed: mean over the CNR grid, +- standard error over paths.

| Radio, path | HF-type, speed | dB | Cyclic blocks, speed | dB |
|---|---:|---:|---:|---:|
| mic, static | +0.4 +- 0.6% | +0.1 | +6.2 +- 0.9% | +1.5 |
| flat to 4 kHz, static | +2.0 +- 0.6% | +0.7 | +2.8 +- 0.4% | +0.6 |
| flat, static | +5.0 +- 0.7% | +0.9 | +5.6 +- 0.8% | +1.0 |
| mic, rural mobile, 146 MHz | +0.1 +- 4.5% | +0.6 | +16.0 +- 2.0% | +2.4 |
| flat, rural mobile, 146 MHz | +14.4 +- 2.7% | +2.1 | +20.4 +- 2.6% | +2.4 |

Static: 5 paths, 6 to 24 dB. Mobile: 16 paths, 8 to 32 dB. Aircraft flutter at 440 MHz (10 paths, earlier seeds): -0.3 and +0.6 dB HF-type on mic and
flat, +0.6 and +0.8 in blocks.

- **Why mobile.** A click lands on a few symbols of a single carrier and on every cell of an OFDM symbol. Most of the gain needs no feedback from the
  decoder: with one pass the blocks keep +11 +- 2% (mic) and +13 +- 3% (flat).
- **Why so little on static.** The earlier screen ([fm-single-carrier-study.md](fm-single-carrier-study.md)) found 0.8 to 3.7 dB over `f55` and `f108`, whose
  20 ms symbols gave up 24% to prefix and pilots. Movable OFDM's 40 ms symbols give up 9%. 16-QAM and below gain nothing.
- On a mic radio the HF-type receiver loses a code step at the top that HF's own receiver does not, so its 0.1 and 0.6 dB there can be improved.

## Choices inside it

- **Roll-off: small.** FM's width goes by average level, not peaks, so the lower peaks of a wide roll-off buy nothing that pays for its symbols.
  Against OFDM on static paths, `sc24`'s ladder: 5%: +0.1 to +0.5 dB; 12.5%: -0.3 to +0.1; 20%: -0.7 to -0.3. In blocks 0% was best; 25% did 0.9 to 1.6 dB worse than that.
  So there is no table to make by width: one roll-off serves every band.
- **Block length.** 480 symbols beat HF's 224 by 0.7 to 1.3 dB on static with HF's receiver, for the words' share (6% against 12%).
- **Ladder.** `sc24`'s constellations and rates did 0 to 1 dB worse than the movable OFDM's 14 codes, which have a faster top step. One ladder for
  both would also let a codeword resent in the other waveform combine.
- **Passes.** Three are enough; eight gained 0.1 dB at most.
- **Level.** What 15 kHz allows is within half a dB of OFDM's, so the same table of levels could nearly serve.

## The receiver

HF's turbo receiver takes noise to be white and the channel to move. On FM it lost 1.5 to 2 dB to OFDM on flat radios in flutter and mobile, on the same
signal that the FM receiver gained 0.6 and 2.1 with. What the FM one has: one channel for the burst, held to 7 to 14 ms of delay; noise by frequency and by
block; clicks followed along the block; the clock fitted again on the first look's symbols (the words alone leave about 5 ppm, too much at 5 kHz).

CPU, one desktop core, Python with the C++ LDPC, 2 s of data, about 1 dB over the edge where a mode is read:

| | OFDM | Cyclic blocks | HF-type, FM receiver | HF-type, HF's receiver |
|---|---:|---:|---:|---:|
| flat, 256-point r.75, 18 dB | 96 ms | 97 ms | 280 ms | 340 ms |
| mic, 64-point r.80, 9 dB | 19 ms | 16 ms | 55 ms | 68 ms |
| flat mobile, 64-point r.50, 16 dB (half the codewords fail) | 32 ms | 67 ms | 151 ms | 383 ms |

These show ratios, not what C++ would take. With the one-second windows each window can be finished, passes and all, while the next arrives.

## Not measured

- Finding the burst: it was given its start. The opening is unchanged in either waveform.
- Decoding window by window: the channel here was fitted on the whole burst.
- Sessions, a Pi, real radios. OFDM with the decoder's feedback was not tried.
- A real radio's limiter and filters decide the mic results most.

## Proposed

1. Single carrier is worth having for mobile. On static paths alone it would not be.
2. Of the two, build the cyclic blocks: the clock fit, channel estimate, pilots, windows and streaming transmitter of `movable` stay, and the new
   parts are one transform at each end, a per-block equalizer and optional decoder passes. It needs one more number in the opening's header to say so.
3. Before a port: sessions with the receiver choosing the waveform, and the first pass alone on a Pi, which has most of the gain at about OFDM's cost.
