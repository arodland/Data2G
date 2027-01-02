# An FM modem that sets itself up

> TLDR: OFDM bursts that open in one narrow band every radio passes, and whose data go on whatever band, tilt and level the receiver
> asks for. Static paths get long symbols with few pilots, mobile ones today's short symbols. In simulation the receiver's own choice
> averages 17.3 kbit/s over 600 random radio pairs, where the best of today's three set-ups averages 15.8 and the baseline band 12.9.
> The long symbols add about 18% on top. It stays at 16 kHz sampling and within today's 15 kHz (26 dB down), and nobody needs to know
> a deviation in Hz. Built, in Python and C++, as FM protocol 7. Simulation only: no radio and no Pi has run it yet.

## The step (scope set 2027-01-01)

Kept: 16 kHz sampling, mobile, 15 kHz occupied at 26 dB down, OFDM. Not needed: a deviation calibration. Single carrier is set aside
until it shows a benefit over this design. The wider goal and the hiss method are at the end.

The operator sets the level once, for the baseline band, as today. That level is a ceiling. The modem backs off from it and never goes
over, because it cannot know how wide a louder signal would be.

## Measured

### Symbols and pilots (`scripts/fm_format_study.py`)

kbit/s at the best code, codewords really decoded, the opening's air time left out. Mic 450 to 3150 Hz, flat 300 to 5650. 8 trials static
(seeds 69000 on), 12 on moving paths (69100 on).

| Symbol, a pilot every | mic static 9 / 20 dB | flat static 10 / 26 dB | flat slow fading 14 / 26 | flat rural mobile 8 / 20 / 32 | flat urban 440 MHz 8 / 20 / 32 |
|---|---:|---:|---:|---:|---:|
| 20 ms, 4 | 8.5 / 12.7 | 10.7 / 24.9 | 15.9 / 22.8 | 3.4 / 11.8 / 24.8 | 2.4 / 8.4 / 19.2 |
| 20 ms, 6 (today) | 9.1 / 14.2 | 12.0 / 27.9 | 17.7 / 25.6 | 3.5 / 13.7 / 27.9 | 2.7 / 9.5 / 23.1 |
| 20 ms, 12 | 9.0 / 15.6 | 13.1 / 30.6 | 19.4 / 28.0 | 4.2 / 15.2 / 28.4 | 3.0 / 9.0 / 23.5 |
| 40 ms, 12 | 10.5 / 16.0 | 13.5 / 31.6 | 20.2 / 28.9 | 3.2 / 14.3 / 30.8 | 2.5 / 9.0 / 23.5 |
| 40 ms, 24 | 10.1 / 16.8 | 14.2 / 33.1 | 20.8 / 30.3 | 3.3 / 14.0 / 31.5 | 2.2 / 9.4 / 22.7 |
| 80 ms, 12 | 9.2 / 15.9 | 13.5 / 31.5 | 19.9 / 28.9 | 2.7 / 13.5 / 28.8 | 2.2 / 7.9 / 21.2 |

- 40 ms with a pilot every 24 carries 11 to 18% more than today's on static paths, and does as well or better on slow fading and aircraft flutter.
- Mobile: short symbols win at low CNR, and nothing separates them for certain above it. 80 ms is the worst.
- Pilots closer than today's gained nothing on any path. An FM audio channel is the radios' fixed response; RF fading arrives as clicks.
  The simulator holds that response exactly still, which real radios may not.

### The receiver's choice (`scripts/fm_band_study.py`)

Nobody is told mic or flat. Random mic, 12.5 kHz mic, flat and 4 kHz flat radios at each end, static path, CNR 8 to 32 dB, the operator's
level -8 to +2 dB off. The receiver has one sounding (`arq.probe`, 1.9 s), then corrects itself on the data bursts it gets.

600 pairs, seeds 5000 on, 40 ms symbols with a pilot every 12 in every column, kbit/s at the best code:

| Pairs | Baseline band | Today's set-ups, best for each pair | Chosen | More than 5% under today's best |
|---|---:|---:|---:|---:|
| Flat at both ends (140) | 14.8 | 22.5 | 23.0 | 16% |
| A mic radio somewhere (460) | 12.4 | 13.8 | 15.5 | 10% |
| CNR 8 to 16 dB (203) | 9.9 | 10.7 | 11.0 | 21% |
| CNR 16 to 32 dB (397) | 14.5 | 18.4 | 20.5 | 7% |
| All | 12.9 | 15.8 | 17.3 | 12% |

- "Today's best" is an operator who never picks wrong. On the first 60 pairs, where every format was tried, the choice got 96% of the best there is.
- It settles in 1.3 data bursts on average.
- **Width.** With the same audio level, other bands and tilts are hardly wider on the air than the baseline. A fixed table of offsets, 1.25 dB at
  most over 108 formats, keeps them all within it on a mic or a flat transmitter.
- Weak spot: under about 12 dB CNR the sounding's tones are too quiet to choose well.

## Format (FM protocol 7, approved 2027-01-01, issue #677)

The burst is `data2g/movable.py`, its reception `receiver.Receiver` (`Accept.movable_s`), the receiver's choice, the request and the sounding
`arq/place.py` and `docs/arq.md` §5; the same names in `native/core`. Studies that name `f55`, `f108` or a TX path run at v1.1, and
`scripts/fm_moved_study.py`'s "today" arm at commit 1b03835, the last with both ladders.

1. **Opening.** Today's `w` preamble and header, 950 to 2100 Hz. `f55` and `f108` openings go, so a receiver listens for one wide band.
2. **Header.** An ordinary `w` burst's is as it was. Two spare `w` submode numbers, 13 and 14, say that the data are on a movable band, in 20 or
   40 ms symbols; the codeword count is in its usual place. Behind them come a pilot and a second word, 110 ms: a code (4 bits), one of 36 bands
   (6), CRC-6. (The proposal had a second word in every burst. This carries the same and costs the narrow bursts nothing.)
3. **Data.** Low edges 300, 450, 600, 900 Hz. Tops 2000, 2400, 2750, 3150, 3700, 4300, 5000, 5650, 6400. Two symbols: 40 ms with a pilot every 24, and
   20 ms with one in 6. One set of codes for all of them, cells dealt over whatever carriers there are.
4. **Baseline.** CONNECT and its answers, DISC, CQ, ID and bursts of control alone always go in baseline modes: `w`, and 450 to 2750 Hz where there is
   more to say. So does everything after two data bursts running are lost.
5. **The request.** The receiver asks for edges, symbol, tilt (-3, 0, +3 dB/octave) and back-off (0 to 8 dB): 2 bytes in a control extension, when they
   change. The code stays in the recommendation field. Each direction has its own.
   It is said until the peer has acted on a burst that carried it. The same 2 bytes ask for a sounding, or for a longer TX delay: a receiver
   that reads two ordinary bursts running by their header copy alone asks, and the sender adds 100 ms, up to 500.
6. **The sounding.** A station with 6000 bytes queued sends one behind its first burst that answers the peer. Behind the first data burst each way, or the first after the far end asks. Kept for that peer for an hour after it was last heard,
   also into another session; the peer is told it is known, and two data bursts lost running drop it.
7. **Settings.** No `--tx-path`. NARROW or WIDE is an upper limit on the top edge. A burst nobody asked for a place for (KISS, bulk) goes on
   450 to 3150 Hz under NARROW, 300 to 5650 tilted +3 dB/octave under WIDE, in 20 ms symbols.
8. **Level.** One fixed gain per band and headroom (`config.FM_TX_POWER`, fitted by `scripts/fm_tx_power.py`), so that a burst can be sent
   while it is being built.

Codewords still go over about 1 s of air, so that decoding starts while a burst arrives.

## Gates

- The `w` opening finds bursts at least as far down as the slowest data mode, and times a 6400 Hz band well enough. Passed, whole bursts
  and streamed (below).
- Sessions on the 26 cells of `scripts/fm_compare.py` beat today's ladder, with no cell clearly worse, mobile ones above all. Passed (below).
- A Pi CM4 keeps up with 6400 Hz at 40 ms.
- Two real radios, one of them on a mic input.

### Whole sessions (`scripts/fm_moved_study.py`)

Bulk ARQ sessions of 120 s on the real modem, movable bands against today's ladder, paired seeds. Today's arm (protocol 6) is given the right radio path and
NARROW or WIDE. The movable arm is told nothing. It is protocol 7 as built, on the C++ core (`tools/with_native.py`); before its margins for late
clicks and short bursts it read +25% and +18%.

- 26 cells, seeds 200 to 205: +22% on average; one cell slower, by 4 +- 6% (mic, static, 28 dB).
- 40 random radio pairs, seeds 500 to 539, each with its own audio corners and the operator's level 6 dB low to 2 dB high: +15 +- 3% over the best of
  today's three set-ups for that pair. Under 90% of it on 4 pairs, two of them mobile.
- On a fading path the model takes half of each burst's news. All of it, or more margin, did 7 to 8 points worse over the eight mobile cells (seeds 100 to
  107; the seeds above are others).

| radio | path | CNR | today, bps | moved | change | +-SE | lost sync, timeouts: today / moved |
|---|---|---|---:|---:|---:|---:|---|
| mic | static | 8 | 3879 | 5137 | +32% | 9% | 0, 0 / 0, 0 |
| mic | static | 14 | 7418 | 9990 | +35% | 3% | 0, 0 / 0, 0 |
| mic | static | 20 | 9843 | 10350 | +5% | 1% | 0, 0 / 0, 0 |
| mic | static | 28 | 10461 | 10081 | -4% | 6% | 0, 0 / 0, 0 |
| mic | flutter@440 | 8 | 3117 | 4335 | +39% | 12% | 0, 0 / 0, 0 |
| mic | flutter@440 | 14 | 7522 | 8149 | +8% | 7% | 0, 0 / 0, 0 |
| mic | flutter@440 | 20 | 7789 | 9276 | +19% | 6% | 0, 0 / 0, 0 |
| mic | flutter@440 | 28 | 8069 | 9834 | +22% | 11% | 0, 0 / 0, 0 |
| mic | mobile-rural | 8 | 482 | 561 | +16% | 29% | 8, 12 / 3, 7 |
| mic | mobile-rural | 14 | 1612 | 1660 | +3% | 17% | 0, 3 / 0, 5 |
| mic | mobile-rural | 20 | 2896 | 3950 | +36% | 10% | 0, 2 / 0, 0 |
| mic | mobile-rural | 28 | 5568 | 6749 | +21% | 8% | 0, 0 / 0, 0 |
| flat | static | 10 | 8571 | 10291 | +20% | 4% | 0, 0 / 0, 0 |
| flat | static | 16 | 14467 | 16204 | +12% | 0% | 0, 0 / 0, 0 |
| flat | static | 24 | 19173 | 21794 | +14% | 0% | 0, 0 / 0, 0 |
| flat | static | 32 | 20853 | 22032 | +6% | 0% | 0, 0 / 0, 0 |
| flat | flutter@440 | 10 | 7197 | 8440 | +17% | 5% | 0, 0 / 0, 0 |
| flat | flutter@440 | 16 | 13705 | 15464 | +13% | 2% | 0, 0 / 0, 0 |
| flat | flutter@440 | 24 | 19173 | 19966 | +4% | 2% | 0, 0 / 0, 0 |
| flat | flutter@440 | 32 | 19465 | 21304 | +9% | 1% | 0, 0 / 0, 0 |
| flat | mobile-rural | 10 | 983 | 1638 | +67% | 42% | 1, 9 / 2, 8 |
| flat | mobile-rural | 16 | 2836 | 4851 | +71% | 10% | 0, 2 / 0, 1 |
| flat | mobile-rural | 24 | 7200 | 9798 | +36% | 13% | 0, 0 / 0, 0 |
| flat | mobile-rural | 32 | 12640 | 14929 | +18% | 8% | 0, 1 / 0, 0 |
| mic | static | ramp | 6579 | 8681 | +32% | 8% | 0, 1 / 0, 1 |
| flat | static | ramp | 10563 | 13356 | +26% | 11% | 0, 2 / 0, 1 |

Simulated only. The simulator hands a sounding over with its burst; the live engine measures its own (`tests/test_fm_moved.py`).

### How far the opening reaches (`scripts/fm_opening_study.py`)

Whole bursts after open-squelch hiss, clocks up to 100 ppm apart, nothing given to the receiver. 40 bursts of 3 codewords a cell, seeds 1000 on.
Bursts not found / codewords lost of those found, %:

| Radio, path, CNR | 20 ms, slowest code | 40 ms, slowest code | Today's slowest (`f55` mic, `f108` flat) |
|---|---:|---:|---:|
| mic static -2 dB | 22 / 100 | 45 / 100 | 100 / 100 |
| mic static 0 dB | 0 / 8 | 0 / 37 | 35 / 100 |
| mic static 2 dB | 0 / 0 | 0 / 0 | 0 / 0 |
| flat static -2 dB | 2 / 100 | 0 / 100 | 10 / 100 |
| flat static 2 dB | 0 / 28 | 0 / 74 | 0 / 10 |
| flat static 4 dB | 0 / 0 | 0 / 0 | 0 / 0 |
| mic rural mobile 4 dB | 25 / 13 | 28 / 14 | 30 / 21 |
| flat rural mobile 4 dB | 25 / 29 | 22 / 38 | 18 / 48 |

- On static paths the opening is found 2 dB or more under where its data are read. On mobile it is lost about as often as today's.
- 300 to 6400 Hz in 40 ms symbols at 256 points r.75 reads every codeword from 20 dB on static, so the narrow opening times it well enough.
- On a flat radio the slowest code over 300 to 5650 Hz is up to 1 dB behind `f108`'s. The receiver would ask for a narrower band there.

### Streamed (`scripts/fm_opening_study.py --stream`)

Through `receiver.Receiver`, 0.1 s at a time, listening for ordinary and movable bursts both. Today's bursts have their header copy here.
24 bursts a cell, seeds 2000 on. Not found / codewords lost of all sent, %:

| Radio, path, CNR | 20 ms | 40 ms | Today's |
|---|---:|---:|---:|
| mic static 0 dB | 0 / 8 | 0 / 32 | 46 / 100 |
| mic rural mobile 4 dB | 25 / 29 | 33 / 38 | 38 / 46 |
| mic rural mobile 8 dB | 12 / 17 | 12 / 18 | 12 / 25 |
| flat static 2 dB | 0 / 31 | 0 / 85 | 0 / 21 |
| flat rural mobile 4 dB | 12 / 39 | 12 / 50 | 12 / 50 |
| flat rural mobile 8 dB | 12 / 19 | 12 / 24 | 4 / 25 |

- No false lock on 140 minutes of hiss and idle carrier, mic and flat. Listening for both takes up to 10% more CPU than for today's alone.
- **A start cut off.** With the carrier late (20 bursts a cell, CNR 20 dB) every burst is read up to 50 ms, 15 to 30% are lost at 100 ms and nearly all from
  150. Today's survive 300 ms by their header copy. On mobile paths the copy gained today's bursts nothing that shows, so the movable ones have none: it would
  be for a TX delay set too short. Ordinary bursts keep theirs, and a receiver that reads one by its copy alone knows that the start was cut. It can
  ask for a longer TX delay, which is part of step 3.

### 512 and 1024 points (`scripts/fm_dense_study.py`)

Static paths, 40 ms symbols, the best code of each size, kbit/s. The radios' own noise and distortion set the limit, so the
audio chain's S/N is swept too. 5 trials a cell, the best code and level picked from the same trials; the receiver is given its timing.

| Radio and band | Chain S/N | CNR | 256 points | 512 | 1024 |
|---|---:|---:|---:|---:|---:|
| flat, 300 to 5650 Hz | 30 dB | 38 dB | 33.0 | 34.3 | 31.6 |
| | 35 | 28 | 33.0 | 34.3 | 34.1 |
| | 35 | 38 | 33.0 | 37.5 | 37.7 |
| | 40 | 28 | 33.0 | 37.1 | 35.4 |
| | 40 | 38 | 33.0 | 37.5 | 41.2 |
| mic, 300 to 3150 Hz | 30 | 38 | 17.6 | 18.3 | 16.9 |
| | 35 | 38 | 17.6 | 20.0 | 20.2 |
| | 40 | 38 | 17.6 | 20.0 | 22.0 |

- Worth up to 14% at 512 points and 25% at 1024, from about 28 dB CNR and with a clean chain. Under about 24 dB CNR, 256 points are as good or better.
- The four directions measured on real radios in 2026-11 read 30 to 34 dB (FT-8800R to the IC-9700's IF), about 30 (TH-D75 to the IC-9700), 22 to 24 and 17.5.
  The first two may carry them. The last two could not.
- The code field's last two values are reserved for 1024 points at r.80 and r.87 (`movable.RESERVED`), to be sent once a real pair of radios reads them: where 512 points gain, 1024 at r.80 gains as much with 4 to 6 dB more CNR, and
  a square Gray set splits into two cheap halves in the demapper, which a 512-point cross does not.

# Background: the hiss method and the wider goal

Set aside for this step.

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

## Proposed with the hiss reading (not built; the list under Format is what is)

1. What is learned belongs to the station and its radio,
   so it is kept between sessions. It is not relearned for each peer.
2. A new station starts as mic, untilted and quiet. CONNECT goes in a mode that decodes near 0 dB CNR, so it has the margin.
3. Each receiver reports the sender's level (0.5 dB steps) and slope in CONNECT_ACK, then again when it has changed.
4. The sender moves its digital level to the path's target and picks the path's shaping. It lowers freely. It raises only up to the
   target, because past that the signal is wider than 15 kHz.
5. The probe goes out behind a connect burst only if the sender has not been sounded before and the receiver's own hiss says it can
   hear WIDE.
6. Each direction gets its own cap: WIDE where the sender's transmit path and the receiver's receive path both carry it. The
   operator's NARROW or WIDE becomes an upper limit.

## Where this could go later

The ideas in this section are based on a description of OfdmFm, without reading its code: one setting for the bandwidth, and everything else learned,
each way apart. They need a higher sample rate and another measure of width, so they are not part of this step.

What a wider band is worth here (`scripts/fm_width_study.py`: flat radio passing 10 kHz, 16 kHz at 99% power, +3 dB/octave, today's pilots
and prefix; an estimate of a good ladder's reach, kbit/s, with up to 256 / 1024 points):

| Top edge | CNR 15 dB | 20 dB | 25 dB | 30 dB | 40 dB |
|---|---:|---:|---:|---:|---:|
| 5.65 kHz | 22 / 22 | 27 / 28 | 29 / 33 | 29 / 35 | 29 / 35 |
| 7 kHz | 23 / 23 | 30 / 31 | 35 / 38 | 36 / 42 | 36 / 44 |
| 8 kHz | 23 / 23 | 32 / 32 | 38 / 40 | 41 / 46 | 41 / 50 |

- Width pays from about 20 dB and 1024 points from about 25. At 15 dB neither does.
- Overhead is the other lever. A third of our air goes on pilots, prefix and code; a fixed path needs fewer pilots
  and a longer symbol. Mobile does not allow that, so it needs its own modes.
- At 8 kHz the 26 dB figure fails as a limit: the first sidebands span 16 kHz, and pass or fail by the height of what is left of the carrier.

What that would take:

1. The FM profile's sample rate goes to 24 kHz or more. Everything frozen at 16 kHz is redone, so this comes first.
2. Bands become edges on one 50 Hz or finer grid, learned each way, in place of `f55` and `f108`.
3. One setting, the bandwidth cap. It sets the drive, from the deviation read.
4. Single carrier waits. Its lead was measured against `f108`'s overhead and 256 points, and each learned band would need a rate and
   filters of its own. Measure it again against the new OFDM.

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
