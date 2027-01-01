# Single carrier on FM: a screen

> TLDR: yes, for the fast modes. From 64 points up a single carrier needs 0.8 to 3.7 dB less CNR than the best OFDM found here at
> the same rate and width on a static path, on mic and flat radios alike. QPSK and 16-QAM stay OFDM: they gain
> nothing much on static, and 16-QAM loses 0.5 to 2.4 dB on mobile. Separately, `f55` on a mic radio is sent badly today, and OFDM's own 256-point modes get 2 to 5 dB
> back by better transmit settings. Simulation only, and the single carrier was given its timing.

Code: `scripts/fm_single_carrier_study.py`. Nothing here changes the modem.

## Setup

- Each single-carrier mode copies an OFDM mode's codeword length, code rate, bits a symbol and width. 2400 Bd in 450 to 3150 Hz
  against `f55`, 4800 Bd in 275 to 5675 Hz against `f108`. Long bursts carry 2100 and 4200 data symbols/s, against 2083 and 4091 cells/s.
- HF's receiver (`data2g.singlecarrier`) with up to 3 passes. OFDM has its decision-directed passes, as in the ARQ.
- Every drive is set for 15 kHz occupied, 26 dB down. Bursts of about 1 s. Payloads, path and noise seeds are paired.
- Three OFDM settings were improved to keep the comparison fair ("best"): the single carrier's constellations, no clipping from
  16-QAM up, and on mic a -3 dB/octave tilt at 85% drive for 64 points and 70% for 256.

## Static paths

CNR for 10% / 1% codeword loss, dB. 32 trials, seeds 68000 on. Gain: 10% points, against the better OFDM column.

| Mode | bps | Radio | OFDM as it ships | OFDM best | Single carrier | Gain |
|---|---:|---|---:|---:|---:|---:|
| f55-64l-r83 | 9118 | mic | 10.9 / 11.8 | 10.5 / 10.9 | 8.8 / 9.0 | 1.7 |
| f55-256l-r67 | 9708 | mic | 13.9 / 14.0 | 11.9 / 12.8 | 9.8 / 10.0 | 2.1 |
| f55-256l-r80 | 11585 | mic | 18.7 / 19.0 | 15.9 / 16.9 | 12.7 / 14.5 | 3.2 |
| f55-256l-r88 | 12712 | mic | 23.6 / >24 | 18.2 / 19.6 | 14.5 / 15.0 | 3.7 |
| f55-64l-r83 | 9118 | flat | 9.4 / 9.9 | 9.7 / 10.0 | 8.6 / 9.0 | 0.8 |
| f55-256l-r67 | 9708 | flat | 10.0 / 10.8 | 10.8 / 11.6 | 8.9 / 9.6 | 1.1 |
| f55-256l-r80 | 11585 | flat | 13.1 / 13.9 | 13.8 / 14.7 | 11.0 / 11.9 | 2.1 |
| f55-256l-r88 | 12712 | flat | 15.7 / 16.0 | 15.7 / 16.1 | 13.0 / 13.9 | 2.7 |
| f108-64l-r59 | 12658 | flat | 10.9 / 11.6 | 11.0 / 11.8 | 8.9 / 9.7 | 2.0 |
| f108-64l-r80 | 17163 | flat | 14.7 / 15.0 | 14.9 / 15.7 | 11.9 / 12.8 | 2.8 |
| f108-256l-r75 | 21508 | flat | 18.8 / 19.8 | 19.4 / 20.0 | 16.6 / 17.0 | 2.2 |
| f108-256l-r87 | 25102 | flat | 22.9 / 24.7 | 23.3 / 23.9 | 19.8 / 20.0 | 3.1 |

Below 64 points (24 trials, seeds 67500 on), loss integrated over the CNR grid: QPSK -0.2 to -0.8 dB, 16-QAM +0.3 to -0.2 dB.

- The advantage is not HF's. Clipping the single carrier cost it SNR at every level tried: FM's width goes by rms, not peaks.
- The fastest mode's is the turbo receiver's. With one pass `f108-256l-r87` needs 22.6 dB, level with OFDM. `f108-64l-r80` keeps 1.8 dB
  of its 2.8.

## Fading paths

Gain over OFDM best, dB, loss integrated over the grid; 40 trials, seeds 67600 on, the receiver told of clicks (below).

| Mode | Radio | Aircraft flutter, 440 MHz | Mobile, rural, 146 MHz |
|---|---|---:|---:|
| f55-16qam-r47 | mic / flat | +0.4 / -0.2 | -0.5 +- 0.4 / -1.4 +- 0.3 |
| f55-64l-r50 | mic / flat | +0.6 / +0.1 | -0.5 +- 0.4 / -1.6 +- 0.4 |
| f55-64l-r83 | mic / flat | +1.4 / +0.8 | +3.1 +- 0.5 / +0.9 +- 0.6 |
| f55-256l-r80 | mic / flat | over 1.5 / +2.0 | +4.1 +- 0.6 / +1.6 +- 0.5 |
| f108-16qam-r41 | flat | -0.2 | -2.4 +- 0.4 |
| f108-64l-r59 | flat | +1.3 | -0.6 +- 0.6 |
| f108-256l-r75 | flat | fails, below | +1.5 +- 0.5 |

## What an FM receiver needs that HF's has not

- **Noise by frequency.** HF's receiver takes noise to be white. An aircraft's reflection puts a beat note in the audio, here up to 450 Hz,
  inside the wide band. It raised the noise estimate everywhere, and 12 of 40 bursts of `f108-256l-r75` failed at any CNR. A notch on that
  line alone brought the two bursts tried back (all codewords read at 21 dB); the same notch at 1500 Hz did nothing.
- **Clicks.** A noise level of its own for each stretch of symbols, from the first look's errors, was worth 0.5 to 1.9 dB on mobile.
- **No Doppler.** Left to find a spread, it took one static burst in 24 to have 2.5 Hz and lost it at high CNR. Fixed at 0.15 Hz.

## Not measured

- Finding the burst and reading its header. It had both for free. Bursts that OFDM did not find were lost by the single carrier too.
- CPU. The wide band has 2.25 times HF's symbol rate. That and a Pi's turnaround decide whether `f108` gets it.
- Real radios, whose filters and limiters are not the simulator's.

## Proposed

1. OFDM's mic transmit settings first (tilt and drive need no wire change; the constellations do). Useful by itself.
2. Single-carrier modes for `f55` from 64-r67 up and `f108` from 64-r59 up. OFDM keeps everything under, control bursts and mobile.
3. Go or no-go before the port: the receiver items above, streamed with its own acquisition, at least 1 dB left at the top, and a
   Pi CM4 inside the turnaround budget.
