# Single-carrier modes for the 500 Hz cap: proposal

> Stage 1 is done and passed (2026-12-30): [single-carrier-500hz-study.md](single-carrier-500hz-study.md) has the design as frozen and the numbers, which replace the
> rough screen's below. What the screen called a leak from the blocks either side turned out not to matter.
>
> The section on recommendation codes is superseded: see there.

> TLDR (2026-12-29, for a decision; nothing here is built): go on to a proper study, with a hard stop if it fails.
> - A rough screen puts a 500 Hz single carrier 2.1 to 3.5 dB ahead of the `n10` mode of about the same rate at 10% codeword loss
>   and equal peak power (AWGN 2.1, MPG 2.1, MPP 2.6, MPD 3.5). As best net rate per SNR from -6 to 20 dB PEP that is 1.3 to 1.5
>   times, about the +30 to 50% guessed before.
> - `n10-256l-r3/4` is still faster from about 22 dB on AWGN, 28 on MPG and 30 on MPP. FSK is faster below about -6 dB on fading paths.
> - The 2400 Hz receiver does not work if it is only scaled down: the equalizer and the header read each need a change. Both
>   were tried in the screen.
> - Doppler is the limit: good to 4 Hz, worse than `n10` at 6 Hz, dead at 10 Hz.
> - It shares `CAP_SINGLE`, so it is in the 1.1.0 final or it is dropped. The go/no-go needs Python only and comes first.

Background: [single-carrier-study.md](single-carrier-study.md) (the 2400 Hz modes, `sc24-*`), `data2g/singlecarrier.py`. The new modes
are called `sc5-*` here. SNR is PEP in 2500 Hz throughout, the displayed scale (threshold + `peak_db`).

## Decisions for the owner

1. Run stage 1 (Python only), with the pass and stop limits under "Staged plan"?
2. Recommendation codes: settled since, by a table a session ("Compatibility").
3. May `sc5` bursts drop their front in a session? It has to be settled by 1.1.0 like the rest. `n10` drops its own.
4. If stage 1 passes, does 1.1.0 wait for the native port and another outcome-model round?

## The rough screen

What was run:

- The Python of `singlecarrier.py` with its constants changed, through the trial of `scripts/single_carrier_study.py`: front, CFO up to 50 Hz,
  clocks 10 ppm apart, end to end. Scratch code, not committed.
- `n10` in the native core with the `lite` channel estimator and unlimited decision-directed passes. `n4` and FSK native too.
- The same seeds, fades and noise for every mode: 972000 on. 100 fades a point on MPG, 64 on MPP, MPD and `nvis-d`, 32 on AWGN. 2 dB steps.
- Bursts of up to 8 s: 5 codewords, 7.4 s. `n10` fitted 4, so its rates are given for 5 (8.04 s). FSK up to 10 s or two codewords.
- The word spacing was picked on other seeds (971000 on).

SNR at 10% codeword loss, dB PEP. "-": not reached in the range tried. The second line of each pair is the `n10` mode of about the same rate.

| Mode | Net bps | awgn | mpg | mpp | mpd | nvis-d |
|---|---:|---:|---:|---:|---:|---:|
| sc5-4-r1/5 | 124 | -6.9 | -0.5 | -4.5 | -2.9 | -0.4 |
| n10-qpsk-r1/5 | 115 | -7.4 | -1.0 | -3.3 | -1.7 | -1.2 |
| sc5-4-r1/3 | 215 | -6.2 | 1.1 | -3.1 | -2.5 | -2.3 |
| n10-qpsk-r1/3 | 199 | -4.7 | 1.5 | -1.6 | -0.4 | 2.0 |
| sc5-4-r1/2 | 323 | -4.8 | 1.9 | -1.1 | -1.0 | -0.3 |
| n10-qpsk-r1/2 | 299 | -2.0 | 4.2 | 1.6 | 2.3 | 13.6 |
| sc5-8-r1/2 | 480 | -1.3 | 5.1 | 2.6 | 2.8 | 3.0 |
| n10-qpsk-r3/4 | 448 | 0.7 | 9.9 | 6.9 | 7.5 | 22.9 |
| sc5-8-r2/3 | 650 | 1.1 | 8.5 | 5.4 | 5.3 | 5.6 |
| n10-16qam-r1/2 | 602 | 3.4 | 10.6 | 8.0 | 8.7 | - |
| sc5-16-r2/3 | 876 | 4.7 | 12.2 | 9.7 | 10.0 | 10.1 |
| n10-16qam-r2/3 | 811 | 6.7 | 13.9 | 11.5 | 13.2 | - |
| sc5-16-r3/4 | 989 | 6.5 | 15.0 | 11.4 | 11.8 | 11.9 |
| n10-16qam-r3/4 | 915 | 8.6 | 16.5 | 13.9 | 15.9 | - |
| sc5-32-r3/4 | 1242 | 10.3 | 18.9 | 15.9 | 16.8 | 17.1 |
| sc5-64-r3/4 | 1494 | 14.3 | 25.2 | 19.8 | 21.9 | - |
| n10-64l-r3/4 | 1383 | 14.7 | 22.9 | 20.8 | - | - |
| sc5-64-r5/6 | 1661 | 18.8 | - | 22.8 | - | - |
| n10-256l-r3/4 | 1851 | 20.9 | 29.5 | 31.5 | - | - |

- The TLDR's dB figures are the mean gap over the six pairs from 199 to 989 bps. The `sc5` mode of each is also 8% faster.
- `sc5-64-r5/6` on AWGN is from a second run (24 trials, seeds 976000 on).

Best net rate, `sc5` / the best of `n10`, `n4` and 500 Hz FSK, bps:

| PEP dB | awgn | mpg | mpp | mpd | nvis-d |
|---:|---:|---:|---:|---:|---:|
| -8 | 100 / 67 | 0 / 44 | 34 / 56 | 10 / 47 | 20 / 41 |
| -6 | 199 / 114 | 69 / 60 | 97 / 59 | 77 / 59 | 81 / 54 |
| -4 | 314 / 193 | 127 / 89 | 174 / 92 | 120 / 67 | 136 / 58 |
| 0 | 480 / 299 | 245 / 178 | 312 / 198 | 314 / 185 | 296 / 140 |
| 4 | 650 / 578 | 385 / 283 | 465 / 370 | 473 / 338 | 465 / 234 |
| 8 | 989 / 811 | 572 / 429 | 650 / 536 | 650 / 449 | 650 / 315 |
| 12 | 1242 / 915 | 782 / 614 | 943 / 763 | 915 / 593 | 896 / 333 |
| 16 | 1485 / 1383 | 924 / 801 | 1125 / 901 | 1032 / 830 | 1017 / 395 |
| 20 | 1485 / 1383 | 1145 / 1027 | 1359 / 1129 | 1184 / 873 | 1168 / 401 |
| 28 | 1485 / 1851 | 1402 / 1476 | 1583 / 1439 | 1448 / 1156 | 1238 / 419 |
| Mean ratio, -6 to 20 | 1.30 | 1.28 | 1.39 | 1.46 | 2.3 |

- On AWGN over 18 dB the table leaves out `sc5-64-r5/6`, whose sweep stopped there.
- `nvis-d` has a 7 ms echo, longer than `n10`'s prefix takes. The word holds it.

One codeword alone, a short message (100 fades, seeds 973000 on), 10% points:

| Mode | Seconds | awgn | mpp | mpd | nvis-d |
|---|---:|---:|---:|---:|---:|
| sc5-4-r1/2 | 2.0 | ≤-2.0 | 0.6 | 0.2 | 2.2 |
| n10-qpsk-r1/2 | 2.3 | -2.0 | 2.8 | 3.8 | 5.8 |
| sc5-8-r2/3 | 2.0 | ≤2.0 | 7.3 | 7.3 | 7.6 |
| n10-16qam-r1/2 | 2.3 | 3.5 | 9.2 | 9.7 | - |

Both have their front there. In a session `n10` leaves it off (0.32 s), and is then the shorter by up to 0.1 s.

Fast fading: 3 ms, 48 fades, seeds 974000 on. Loss at 24 dB:

| Doppler | sc5-4-r1/2 | sc5-8-r2/3 | n10-qpsk-r1/2 | n10-16qam-r2/3 |
|---|---:|---:|---:|---:|
| 3 Hz | 0% | 0% | 0% | 21% |
| 4 Hz | 0% | 0% | 2% | 31% |
| 6 Hz | 21% | 100% | 0% | 79% |
| 10 Hz (hilat-m) | 100% | 100% | 29% | 100% |

What it cannot show:

- Sessions: turnarounds, control words, resends, the gear shifter. Only a loss study can.
- The streaming receiver, false locks, native code, or a Pi's time.
- Real stations: no amplifier model, no 500 Hz IF filter, no carriers or neighbours in the band, nothing on air.
- Differences under about 1 dB. MPG moves about that much between sets of fades at this size.

## What scaling breaks

1. The equalizer. It takes a data block and its word as one cyclic frame, which needs a word longer than the pulse's tails and the echoes. 32 symbols
   are, 8 are not.
   - Unchanged, `sc5-8-r2/3` still loses 44% on MPP and 49% on MPD at 24 dB (32 fades, seeds 972000 on). `sc5-16-r3/4` loses 68% and 99%.
   - The change: a frame 32 symbols longer than the data block, and what the blocks either side leak into it counted as noise. All
     results above have it.
2. The header. At 444 symbols/s it lasts 108 ms or more, and the front's CFO is only good to 3 Hz, so adding it up in phase loses some.
   - That, not decoding, is what loses the slowest modes' bursts. 96 bursts a cell, seeds 975000 on, missed:

   | Cell | 48 symbols, one CFO (as in the tables) | 96 symbols, one CFO | 48, seven CFOs | 96, seven CFOs |
   |---|---:|---:|---:|---:|
   | sc5-4-r1/5, awgn -6 | 7 | 18 | 0 | 0 |
   | sc5-4-r1/5, mpp -4 | 10 | 20 | 3 | 1 |
   | sc5-4-r1/5, mpp -2 | 6 | 10 | 2 | 0 |
   | sc5-4-r1/3, mpp -2 | 4 | 9 | 2 | 0 |

   - So the two slowest modes should do better than the tables say. A longer header helps only with the CFO search.
   - One burst in 96 then read its header and lost its data, its CFO 9 Hz off: one step of the words' ambiguity (1 / 108 ms). Taking the CFO from
     the header's search should cure it.
3. The top modes. `sc5-64-r5/6` keeps a loss floor on AWGN. With 16-symbol words it goes (0% at 18 dB against 18%), but words that far apart (216
   ms) are too few for MPD. It is the first estimate from a short word. Not solved.

## Waveform

| | sc24 | Proposed sc5 | Why |
|---|---:|---:|---|
| Symbols/s | 2133 | 444.4 | 18 samples a symbol at 8 kHz; the receiver runs at 8000 / 9 Hz |
| Roll-off | 0.125 | 0.125 | 500 Hz in all, 1250 to 1750 Hz. The same envelope, so the same clipper and constellations |
| 99.9% of the power | | 1262 to 1739 Hz | Measured, clipper included |
| Known word | 32 symbols, 15 ms | 8, 18 ms | Holds 7 ms of echo |
| Data block | 224, 105 ms | 40, 90 ms | See below |
| Word to word | 120 ms | 108 ms | |
| Share of symbols that are data | 87.5% | 83.3% | |
| Header | 96 symbols, 45 ms | 96, 216 ms | With a CFO search. The tables have 48 |
| Pulse tails | 24 symbols | 16 | 36 ms an end |

- 400 symbols/s at roll-off 0.25 has the same width and shorter tails, for 10% less rate. Not tried. Stage 1 should.
- The equalizer's frame is 72 symbols, 144 samples: a good FFT size.

Word spacing, 48 fades, seeds 971000 on, codeword loss:

| Word, data | Every | Data share | 16-r3/4, mpd 12 dB | 4-r1/2, mpd -1 dB | 4-r1/2, mpp -1 dB |
|---|---:|---:|---:|---:|---:|
| 8, 40 (picked) | 108 ms | 83% | 5% | 12% | 3% |
| 6, 42 | 108 ms | 87.5% | 16% | 21% | 9% |
| 8, 56 | 144 ms | 87.5% | 17% | 27% | 10% |
| 12, 84 | 216 ms | 87.5% | 79% | 38% | 10% |
| 8, 88 | 216 ms | 92% | 96% | 62% | 22% |

- So the spacing was the main risk, as feared, and 108 ms answers it up to 4 Hz. No spacing tried reads at 10 Hz.
- MPG does not care: 35 to 36% in all of them at 12 dB.

Bursts:

- A codeword is 480 to 500 symbols, 1.35 s with its words. All ten modes have LDPC codes the project already has (`8-r1/2` as 720 bits in 1440: 1500
  would want a new shift table).
- One codeword is 2.0 s, five 7.4 s, eight about 11.5 s, inside the shifter's 12.05 s. A 96-symbol header adds 0.1 s for each copy.
- Codewords are dealt round-robin over the whole burst, as in `sc24`.
- Replies stay with `n10-ack-4f` (1.4 s) and the FSK modes. Connect, CQ and ID frames keep their modes.

## Modes

Ten, as in the tables. Data symbols come at 370 a second, so the raw rates are 741 bps (4 points), 1111 (8), 1481 (16), 1852 (32) and 2222 (64), times the code
rate.

- `4-r1/5` beats FSK from about -6 dB on fading paths (97 against 59 bps on MPP). Under that `fsk8r50` and `fsk16r25` stay. Nothing slower is proposed, and
  no BPSK.
- `4-r1/3` to `16-r3/4` each beat the `n10` mode beside them on all five channels. This is the case for the work.
- `32-r3/4` fills the hole between `n10-16qam-r3/4` (915 bps) and `n10-64l-r3/4` (1383), which is 6 to 7 dB wide.
- `64-r3/4` and `64-r5/6` are doubtful: level with `n10-64l-r3/4` or behind it on MPG. They stay only if stage 1 cures the loss floor.
- `16-r2/3` and `16-r3/4` are 1.7 to 2.8 dB and 13% apart, the likeliest near-clones. Prune by the study's measure, 0.5 dB on average.
- No `n10` mode goes. 1.0 stations, replies, connect frames, 6 Hz fading and the top still need them.
- These modes may be dominated by `sc24` where the cap allows it. That is no reason to drop them.

## Lock and listening

- Front: `front.FAMILY[6]`, reserved in 1.0. Every listener already scans for it, so idle listening costs nothing more. A station without the modes logs an
  unknown waveform and holds off by energy.
- CFO: the front's +-150 Hz search, then the header at seven CFOs over +-4.5 Hz.
- No existing search is narrowed.
- Dropped fronts: open. `sc24` finds a burst by two 32-symbol words. Two of 8 symbols have a quarter of the symbols, so the header would have to be part of
  the search.
  - Keeping the front costs 0.32 s: 4% of a 7.4 s burst, 16% of a one-codeword one.
  - In a 500 Hz session this search would replace the `sc24` one, not add to it.
- Raspberry Pi 4, scaled from the `sc24` timings by symbol rate, not measured:

| | sc24 on a CM4 | sc5, estimate |
|---|---:|---:|
| First look while the burst arrives | 5 to 7% of a core | 1 to 2% |
| One more pass, 10.8 s burst, one thread | 520 to 740 ms | 110 to 150 ms |
| Header, once a burst, one thread | 64 ms | about 110 ms for seven CFOs, less if the words place it first |

## What is reused and what changes

Reused as is: the turbo passes, the channel fit, the demapper, the clipper, the constellations, `ModemRx`'s passes and resends, the streaming path, the
setting in every front end.

Sizes are estimates. For scale, the ARQ step of `sc24` (f875b33) was 49 files and 837 lines added.

| Part | Files | Lines, about |
|---|---|---:|
| Layout constants become the band's, not the module's | `data2g/singlecarrier.py` (98 of 1215 lines use one) | 120 |
| The same in C++, where they are compile-time and size arrays | `native/core/singlecarrier/singlecarrier.{cpp,hpp}` (183 of 2118 lines) | 250 |
| Equalizer frame and leakage, header CFO search, both languages | the same files | 120 |
| Bands, modes, word, tables | `tools/gen_native_tables.py`, `native/core/tables/singlecarrier.hpp`, generated files | 50 |
| Widths, codes by cap | `data2g/arq/{modes,policy,link}.py`, `data2g/kisslink.py` and their C++ | 150 |
| Shifter readings (`SINGLE_AS` is a `w48` mode), predictor band | `data2g/arq/{policy,predictor}.py`, `native/core/arq/{policy,predictor}.cpp`, `scripts/cnp_outcome.py` | 100 |
| Dropped fronts, if wanted | `data2g/{receiver,singlecarrier}.py` and their C++ | 80 |
| Tests | `tests/test_singlecarrier.py`, `test_native_singlecarrier.py`, `test_single_arq.py`, `native/tests/test_singlecarrier.cpp` | 250 |
| Text: "2300 Hz or wider" is no longer true | settings dialog, web page, `options.cpp`, user guide, arq.md, universal-front.md | 60 |

- The `sc24` signal must not change by a bit, and its decodes only where a paired run shows no loss. The equalizer change could be on for the narrow band
  only.
- The per-band constants are the riskiest edit: the C++ is tuned around fixed sizes, and `sc24`'s Pi timings must hold.

## Compatibility

The owner's decision (2026-12-29): the modes go in before 1.1.0 final or are dropped, and they share `CAP_SINGLE`.

- `CAP_SINGLE` then says "takes both widths". A station cannot offer one of them only.
- So these are fixed for good at 1.1.0: the front (`FAMILY[6]`), symbol rate, word, spacing, header, mode numbers, codes, constellations, recommendation
  codes, and whether fronts may be dropped. A later change to any needs a new bit or version.
- Every 1.1.0 station must also receive all of them, whatever its shifter picks.
- No version bump: `PROTOCOL_VERSION` and the ARQ's `VERSION` stay. 1.0 stations do not set the bit, so they are never sent such a burst or told to use one.
- A 1.1.0 beta without these modes will not work with the final in 500 Hz single-carrier sessions. That is accepted.
- If they are dropped, nothing is left behind: `CAP_SINGLE` keeps today's meaning and `FAMILY[6]` stays reserved.

Recommendation codes. Superseded (2026-12-30): a session where both ends have `CAP_SINGLE` uses one fixed table, chosen at connect by its cap (#633,
`modes.SINGLE_TABLES`). `sc5` would add tables for the 500 and 1200 Hz caps, its mode numbers from 76 up. Ten modes fit in both, so neither option
below is needed. As first written, for the record: the core word's 6 bits are used up, 53 to 62 are `sc24`.

| Option | For | Against |
|---|---|---|
| Codes 53 to 62 mean `sc5` where the cap is 500 or 1200 Hz, `sc24` at 2300 (proposed) | No airtime. Both ends know the cap. `sc24` is never allowed under 2300 anyway | Ten modes at most. `encode` and `decode` take the cap, about 8 call sites a language. `sc5` is not offered at 2300 |
| Extended codes from 66 (`T_REC_EXT`) | No change to the table's meaning, and any cap | 3 B in each control word. A 4-byte ACK holds the core word alone, so `n10-ack-4f` needs a second codeword, 0.57 s a reply. A nod cannot follow such a code |

Whether `sc5` helps at the 1200 Hz cap (against `w`) was not looked at. If it does not, the shifter leaves it out there.

Outcome model: a retrain is needed, since the shifter only offers modes the model knows.

- A new band input and ten mode descriptors, started from the `s24` ones, as `cnp_outcome.py --extend` did for `sc24`.
- New sessions at the 500 Hz cap, over the usual channels, and 5 to 8 Hz fading where the model must learn to go back to `n10`. The `sc24` rounds took about 370,000
  rows in all; this is one cap, so fewer.
- It must not cost the 2300 Hz cells anything: judged there too.
- `predictor.cpp` is generated again with it.

## Risks and unknowns

- The gain in sessions. Bursts are often shorter than 7.4 s, and the front, words and header weigh more in them.
- Fronts: if `sc5` keeps its front and `n10` does not, one-codeword messages gain sensitivity but no time, and may lose 0.1 s.
- The outcome model must see fast fading. A wrong pick at 6 Hz or more loses whole bursts of 7 s.
- A 500 Hz IF filter cuts the band's edges. Not simulated. `n10` has the same trouble, but its codewords can lean on the middle carriers.
- A carrier or a neighbour inside 500 Hz is a larger share of the signal than in 2400 Hz. `without_lines` takes about 5 Hz out with each, 1% here.
- 1.1.0 already has a new estimator, baseband ACE and `sc24`. This adds a third native change to test on air before it.
- `sc24` itself could regress from the shared code.

## Staged plan

Each stage ends in a stop or go. No native, ARQ or training work starts before stage 1 passes. dB are at 10% codeword loss, PEP, paired with `n10` on seeds nothing
was tuned on.

1. Go/no-go, Python only. First of all, so a "no" costs 1.1.0 nothing.
   - Build: per-band constants, the equalizer change, the header's CFO search, behind a study switch.
   - Try: 400 against 444 symbols/s, header 48 or 96, words of 8 with 40 or 48 data symbols, the top modes' loss floor, finding bursts without fronts.
   - Then freeze it, and measure once: 200 fades a point on MPG, MPP and MPD, 100 on AWGN and `nvis-d`, 1 dB steps, 1 and 5 codewords, `n10` with
     the `lite` estimator. Also the PA and carrier faults of the 2400 Hz study, and a 500 Hz filter.
   - Pass, all of: the mean gap over the six pairs from 200 to 990 bps is at least 2 dB on MPP and MPD and 1.5 dB on MPG and AWGN; no pair is
     more than 0.5 dB behind on MPP or MPD; bursts of one codeword gain at least 1 dB on MPP and MPD.
   - Stop, any of: that mean is under 1 dB on MPP, MPD or MPG; `sc24` loses more than 0.2 dB from the shared code; an hour each of noise and of `n10` bursts
     gives a false lock.
   - In between: the owner decides. A 1 dB gain is not worth freezing a format for in a hurry.
2. Native port and a Raspberry Pi 4.
   - Pass: decodes within 0.2 dB of Python's; one more pass on an 11 s burst within 0.3 s on one thread; idle listening unchanged; `sc24` timings within
     5%.
   - Stop: a pass over 0.6 s that does not come down.
3. ARQ and outcome model: codes, shifter, sessions at the 500 Hz cap, one training round.
   - Judge: loss study, 12 seeds x 600 s, PEP 5, native, cap 500, on AWGN, MPG, MPP, MPD, `nvis-d`, 4, 6 and 10 Hz. The same model with `CAP_SINGLE` on and off. Chat
     probe too.
   - Pass: `n10`'s delivered rates reached at least 1.5 dB lower on average on MPG, MPP and MPD; no cell more than 0.5 dB worse beyond 2 standard errors; chat
     no slower; the 2300 Hz cells level.
   - Stop: under 1 dB on average, or a loss at 6 or 10 Hz that one more training round does not cure.
4. On air, by people: a recording of all modes against `n10` at one peak, then sessions at the 500 Hz cap. Pass: no format fault, and
   `sc5` not behind `n10` over the recordings.
5. Before the release candidate: in, with the format frozen, or out, with the table rows and the code removed.
