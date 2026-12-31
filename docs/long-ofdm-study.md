# Long-symbol OFDM against single carrier

Study, 2026-12-31, on master 027bb1f. Nothing here is in the modem.

TLDR: OFDM with twice the carriers, half the symbol rate and half the pilots is about 3 dB better than our 50 Hz grid at 8300 bps, and does
not replace single carrier.

- Under about 7 kbps, and on fast fading, single carrier needs 1.5 to 5 dB less.
- At 9200 bps the two tie on AWGN and MPP, and the long symbols win 1.6 to 2 dB on slow fading.
- A 7 ms echo is past its guard: it fails on `nvis-d`, where single carrier works.
- It needs about four passes of decoding and channel estimation. With one it is 2 to 4 dB behind single carrier.
- 256-point single carrier, tried only to make the comparison fair, did better than either at the top.

## What was tried

| | Now | Long symbols |
|---|---|---|
| Carriers, 2400 / 500 Hz | 48 / 10 | 96 / 20 |
| Spacing | 50 Hz | 25 Hz |
| Guard | 4 ms of 24 | 5 ms of 45 |
| Pilots | 1 cell in 6 | 1 in 12, moving 5 carriers a symbol |
| Data symbols a second, 2400 / 500 Hz | 1667 / 347 | 1956 / 407 |

The rest is Data2G's: LDPC codes, 3840 coded bits (3000 at 500 Hz), bursts of about 10 s, clip and filter with or without constellation
extension. The headroom was swept for the 16- and 64-point sets, and learned together with the points for new 64- and 256-point ones.

The long-symbol arm is a bench in torch. It is given the timing, the carrier frequency and the noise level, and not the channel, its delays
or its spread. After the first look it estimates the channel again from decoded data and takes the clipper's distortion out. With one look it
puts `w48-64l-r3/4` 0.5 dB (AWGN) and 0.1 dB (MPP) from where the real receiver does. The single-carrier arm is the real modem: front,
header, `ModemRx`. Both see the same fades.

## Results

PEP over the noise in 2500 Hz, dB, for 10% of codewords lost. 24 fades a cell (48 for MPG and MPA from 8300 bps): under 0.5 dB is a tie. bps
is within the data, without front, header or lead-out.

| bps | Waveform | AWGN | MPG | MPA | MPP | MPD |
|---|---|---|---|---|---|---|
| 2753 | `sc24-8-r1/2` | 5.9 | 10.3 | - | 8.7 | 8.5 |
| 2754 | long, QPSK r0.71 | 8.2 | 13.8 | 13.8 | 13.5 | 13.6 |
| 5538 | `sc24-16-r3/4` | 12.9 | 18.7 | 18.4 | 17.3 | 16.8 |
| 5541 | long, 16-QAM r0.72 | 15.2 | 20.2 | 20.3 | 20.0 | 21.2 |
| 8307 | `sc24-64-r3/4` | 19.0 | 25.6 | 25.3 | 24.1 | 24.6 |
| 8311 | long, 64 learned r0.72 | 19.8 | 25.4 | 25.3 | 25.9 | about 29 |
| 9240 | `sc24-64-r5/6` | 21.4 | 28.9 | 28.4 | 27.2 | - |
| 9224 | long, 256 learned r0.60 | 21.7 | 26.9 | 26.8 | 27.7 | fails |
| 10984 | long, 256 learned r0.71 | 25.1 | 30.4 | 30.3 | 31.8 | - |

500 Hz:

| bps | Waveform | AWGN | MPG | MPA | MPP |
|---|---|---|---|---|---|
| 1831 | `sc5-64-r5/6` | 14.9 | 22.8 | 22.4 | 21.0 |
| 1834 | long, 256 learned r0.57 | 15.2 | 21.0 | 19.5 | 20.2 |
| 2067 | `n10-256l-r3/4` | 21.6 | 28.6 | past 29 | 28 |
| 2060 | long, 256 learned r0.64 | 16.8 | 22.9 | 21.7 | 22.9 |

`64-r5/6` here still had 3.3 dB of headroom. It has 4.0 since, worth 0.3 to 0.8 dB.

The grid alone, one receiver and limiter, 64 points at 8310 bps: 23.0 dB for the 50 Hz grid and 20.4 for the 25 Hz one on AWGN, 29.1 and 25.7
on MPP. Fewer cells go to guard and pilots, so the code can be stronger.

## Why single carrier keeps its lead

- Its envelope: peak over mean is 3.7 dB for `sc24-64`. The long-symbol modes have 4.4 (QPSK) to 6.4 dB.
- An echo or a fast fade is the equalizer's work there. OFDM needs the guard and the slow symbols to agree with the path.

## Its cost

- 9200 bps, 256 points, one pass / two / four: 23.6 / 22.2 / 21.7 dB on AWGN, 32.5 / 29.5 / 27.7 on MPP.
- The whole-burst channel estimate takes seconds a pass on fading. In windows of 72 symbols it takes 0.5 to 0.9 s for the first look and 0.03 to
  0.3 s for each later one, on one desktop core in Python (2 s and 1.1 s on MPD), and gives away 0.3 dB at most. A whole `sc24` decode takes
  0.15 to 0.5 s in C++.

## If it is looked at again

- The top of the ladder on slow fading is the only place it won.
- The pilots' step a symbol must share no factor with their spacing. A step of 8 in 12 only ever reached every fourth carrier, and cost up
  to 5 dB at 500 Hz.
- Not tried: ARQ sessions, real recordings, neural channel estimates, a synchronizer for the new grid.
