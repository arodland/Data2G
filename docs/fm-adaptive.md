# An FM modem that sets itself up (proposal)

> TLDR: today an FM operator picks `--tx-path mic|flat`, picks NARROW or WIDE, and sets the level by pinging until the
> advice stops. In simulation the far end can work all three out. With the squelch open and no carrier, a discriminator's
> hiss has a level in Hz that its IF filter sets, so a burst compared with that hiss gives the sender's deviation in Hz,
> frequency by frequency, whatever the receiver's own response and gain are.
> Not tried on a real radio: no FM recording with a hiss stretch is left. That test comes before any code in the modem.

Study: `scripts/fm_adapt_study.py`. Nothing here changes the modem yet.

## What is measured

| Wanted | From | Airtime |
|---|---|---|
| My receive path, mic or flat, and whether it carries WIDE | my own idle hiss | none |
| Your transmit path: mic rises 6 dB an octave, flat 0 | any burst of yours over my hiss | none |
| Your deviation in Hz, so the level change you need | the same | none |
| Whether your transmitter carries WIDE | tones up to 5.4 kHz (the ping's probe) | 1.9 s, once |
| Where your limiter starts | the probe's staircase, or data bursts' MER | the same 1.9 s |

## Results, simulated

| | Probe (1.9 s) | One CONNECT burst (`qpsk-r1/5`) | A ping today |
|---|---|---|---|
| Transmit path named wrong: static / flutter / mobile | 0.2 / 0.2 / 0.8% | 10 / 10 / 12% | not named |
| Level error, 1% to 99% of pairs, static | -1.5 to +1.7 dB | -8.3 to +1.8 dB | -14.9 to +8.5 dB, after one step |
| Level error, median, any path and radio | within 0.3 dB | within 0.3 dB | -4.5 to +1.0 dB |
| WIDE found where both ends carry it | 82 of 88 | cannot tell | 43 of 88 |
| WIDE claimed where they do not | 2 of 1189 | cannot tell | 20 of 1189 |

The probe's columns count the pairs it answered (1277 of 1500).

Random pairs of mic, 12.5 kHz mic, flat and 4 kHz flat radios, the two ends independent; CNR 8 to 32 dB; the sender's level up
to 10 dB off; IF filters 11 to 18 kHz; static, flutter and mobile paths.

- The IF filter's width is not known and is most of the bias: +0.9 dB at 11 to 13 kHz, -0.6 dB at 16 to 18.
- The probe gives no answer when its tones are not heard: 36% of pairs at 8 to 14 dB CNR, 2% at 26 to 32. The CONNECT burst
  was heard in all but 3 of 1500.
- With the squelch closed there is no hiss. The path then comes from S/N times f squared: 1 to 3% wrong on static and flutter,
  24% on mobile. The level falls back to the staircase, which one step leaves up to 14 dB off.

## Proposed behaviour

1. `--tx-path auto` becomes the default; `mic` and `flat` stay as overrides. What is learned belongs to the station and its radio,
   so it is kept between sessions. It is not relearned for each peer.
2. A new station starts as mic, untilted and quiet. CONNECT goes in a mode that decodes near 0 dB CNR, so it has the margin.
3. Each receiver reports the sender's level (0.5 dB steps) and slope in CONNECT_ACK, then again when it has changed.
4. The sender moves its digital level to the path's target and picks the path's shaping. It lowers freely. It raises only up to the
   target, because past that the signal is wider than 15 kHz.
5. The probe goes out behind a connect burst only if the sender has not been sounded before and the receiver's own hiss says it can
   hear WIDE.
6. Each direction gets its own cap: WIDE where the sender's transmit path and the receiver's receive path both carry it. The
   operator's NARROW or WIDE becomes an upper limit.

The report and the probe's place are on-air changes to the FM profile (FM protocol 7). FM is not released, so nothing is broken.

## What it cannot do

- Undo compression ahead of the modulator. With the IC-9700 at USB MOD 40%, cutting the sound card by 36 dB lowered the received
  level by 0.5 dB (2026-11-22). The modem can tell the operator: the level does not follow.
- Raise a sound card that is at full scale. The FT-8800R through a DigiRig was 7 dB under target at 100%.
- Tell a 12.5 kHz radio from a 25 kHz one by level alone. Its limiter is half as high, so it needs the staircase, or the operator.

## Before building it

1. Record 30 s of open-squelch hiss and then bursts at three known levels, on each receive path of the four test radios. Gate: the
   deviation read from the hiss is within 2 dB of the IF recording's, and every path is named right.
2. Write the wire format and get it approved.
3. Receiver side first (hiss, per-burst reading, a log line), since it is useful alone; then the report; then the sender acting on it.
