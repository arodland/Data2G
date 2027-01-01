# Universal front (#375): wire proposal for 1.0

Status: approved 2026-11-29, implemented. Every HF burst has a front
(`data2g/front.py`, `native/core/front`, the receivers, CAP_NOFRONT); FM
keeps today's format. The study switch (`DATA2G_FRONT`) is gone (the user,
2026-11-30). CAP_NOFRONT (advertised
unless `Session.nofront` is off: the host's "Drop fronts in sessions",
`--no-drop-fronts`, `Engine::set_nofront`) and the c32r62 light front are part of it
(the user, 2026-11-29); the 8-symbol OFDM front and the control-only copy
were measured and removed. TX, `receiver.receive_any`, the streaming
`Receiver` and priming read it. Under the front, sensing is energy-gated,
burst lengths count the front, DISC gets two tries in its 29 s budget, and
a front lock supersedes an unconfirmed OFDM one (section 8a). Python idle
CPU on noise, 120 s: 0.021 s per audio s against 0.125 today. The
configuration measured last is in section 8a. Every number
below is from the offline screens on branch `study-universal-front`
(`scripts/front_floor.py`, `front_search.py`, `front_ofdm.py`,
`front_cpm.py`, `front_false.py`; each docstring has its seeds and full
tables) against `next` at ee34886.

TLDR: every burst starts with one short FSK front from a small fixed
family, and idle listening runs only those templates, plus a cheap second
stage, instead of every band's preamble search and every CPM grid's track.
- OFDM bursts: a 0.32 s front whose pattern names the sync band. The band
  keeps its preamble (fine timing and CFO, no search) and its own header.
  Decoding is within 0.3 dB of today; airtime is +0.32 s a burst.
- Floor (CPM) bursts: c16r25's front and a new 12-bit header (1.6 s). They
  replace the burst's own front, header copies and mid block. Within
  0.3 dB of today except mpg, at about today's airtime.
- Dup floor bursts also carry a second header copy behind a mid front,
  2.5 s on: 2.4-3.1 dB on mpg for 1.6 s.
- Reserved patterns let a 1.0 receiver tell an unknown waveform from
  noise.

All dB figures are 10% failure points, average power in 2500 Hz, AWGN /
MPG / MPP / MPD, unless marked. A constant-envelope front sits a further
3.0-4.3 dB above an OFDM body at equal PEP; that credit is not in the
figures.

## 1. Why

- Idle listening searches every OFDM sync band (`w`, `n10`, `w48`) and
  every CPM grid at full cadence (AGENTS.md section 8). It is the main
  idle cost on a Pi, and optimisation (#279, #280, #349) is at diminishing
  returns.
- The PHY header can't say "a newer station" or "skip this long": the
  version is only a CRC seed, and an unknown mode looks like silence.
- 1.0 is the one compatibility break with goodwill to spare.

Python proxy for the change (noise, CPU s per audio s): the full receiver
0.135, the OFDM bands alone 0.066, one front template 0.003-0.004 naively
streamed. Ten templates (8 family, `C`, `C'`) come to 0.03-0.04, about a
quarter of the full receiver, before the second stage and with no native
work or shared spectrogram. Not a Pi number (section 9).

## 2. The fronts

Two grids, both inside the 500 Hz core around 1500 Hz:

| Front | Grid | Length | Use |
|---|---|---|---|
| `F0`..`F7` | 8 tones, 50 Hz apart (20 ms symbols) | 16 symbols, 0.32 s | OFDM bursts: `F0` w, `F1` n10 (and n4), `F2` w48. Light front: `F3` c32r62. `F4`..`F7` reserved |
| `C` | 16 tones, 25 Hz apart (40 ms symbols) | 16 symbols, 0.64 s | Floor bursts (c16r25, c8r50, c8w50): c16r25's front as today |
| `C'` | the same grid | 16 symbols, 0.64 s | Mid front, dup floor bursts only: `C` reversed |
| `N` | tones 4..10 of the same grid (181 Hz), sent 12.5 Hz up | 24 symbols, 0.96 s | The 200 Hz head (section 5a). Nothing sends it in 1.0 |

- The family (`front_ofdm.FAMILY`, `front_search.py --family 8`): no
  pattern matches itself at another placement, or another pattern at any
  placement, on more than 4 of 16 symbols, within the +-150 Hz search.
  Each tone is used twice. Non-periodic, per AGENTS.md section 8.
- The light front (`front.LIGHT_GRIDS`): a c32r62 burst opens with `F3`,
  then its own burst less its front block (header copies and mid block
  kept), not the floor head. Its own sync and headers are 1.25 s against
  the head's 1.6 s; up to +17% on floor and severe loss-study cells
  (section 8a).
  - When `F3` fades, the receiver finds the burst by its mid block and both
    header copies (`cpm.find_mid`, #598), about 3.6 s after its start. It
    looks only with nothing pending and while energy stands over the noise
    floor (`Receiver._find_light_mid`).
  - `scripts/light_mid_study.py` (2026-12-28, streamed, 1000 fsk32r62-r1/3
    bursts a cell at its 10% point, missed without -> with): mpg 46 -> 2,
    mpp 17 -> 0, mpd 3 -> 0, awgn 0 -> 0; dup on mpg, 4 dB lower, 139 -> 25.
  - No false c32r62 lock in 80 h of noise, OFDM bursts, other grids' bursts,
    carriers and CW.
- Why 8 x 50 Hz for OFDM: at 0.32 s it found bursts 1.2-5.9 dB lower than
  today's OFDM acquisition. 4 tones at 100 Hz lost at equal length.
- Why 16 x 25 Hz for floor: at equal length the 8 x 50 Hz grid was about
  1 dB worse there.
- Mid fronts shorter than 16 symbols (8, 6) kept little of the second
  copy's gain (mpg -8.7 and -8.8 against -10.6), so `C'` is full length.

## 3. Detection

Per template, on one decimated tone-energy spectrogram per grid:

1. Share score: cpm.detect's coarse stage (mean energy share on the
   pattern, T / 4 hops, quarter-bin CFO, whole bins to +-150 Hz). The
   thresholds below give 0.002-0.003 reads/s on white noise:
   - `F*`: 0.178.
   - `C`: 0.092 (0.078 since section 7a, where the header's read is the gate).
   - `C'`: 0.091 (likewise).
2. Second stage, needed: the pattern's tone LLRs (`cpm.tone_llr`) summed
   at the coarse placement, over 10 (scaled by length for shorter
   patterns; `C` and `C'` 6 since section 7a).
   - Without it, other modes' FSK data on the same tones cleared stage 1
     116-146 times a second per pattern. A hard-decided row is a share of
     1 or 0, so 3 coincidences of 16 pass.
   - With it, every source stays within 4x of white noise's rate:
     interference presets, CPM and OFDM data at 20 dB, and 139725 s of
     recordings (0.0008/s for the family).
   - End to end it costs at most 0.1 dB.
3. Fine timing and CFO, as cpm.detect's fine stage. The front's CFO is
   noise-limited: 90% within 3 Hz at -7 dB. That cost n10 and n4 1-2 dB
   when the OFDM receiver used it directly, hence the preamble refine in
   section 4.
4. A stream scans in steps. A front that starts past a step's end is left
   to the next one, its edge before the end with it. The steps end on
   multiples of 80 samples (`SCAN_STEP`), so that both sides agree on
   which holds it. Before, 0.4% of start positions gave a first lock
   about 50 samples early and up to 6 Hz off, which mostly failed.

`N` is one more template on the floor grid's spectrogram. Its gates are
loose (share 0.068, second stage 4 scaled by its length), as `C`'s are
since section 7a. It is longer than the others, so a stream scans it
further behind its newest sample (25 symbols, not 17), and the burst fronts
are found as early as before.

A hit on a reserved pattern is logged as "unknown waveform" and holds BUSY
by energy; no header is read.

## 4. OFDM bursts

On air: `F<band>` (0.32 s), then the burst exactly as today (preamble,
header, frames). Receive:

1. A front over both thresholds names the band.
2. The band's preamble refines timing and CFO from the front's estimate
   (`sync._refine`: no search).
3. The band's own header is read as today (CRC-6 and score floor). Noise
   passes it on 15 of 3000 reads for n10 (w 3, w48 0), so at 2e-3 reads/s
   per pattern false accepts run about 1e-5/s.

End to end (first codeword decoded, seeds 375000..375299), new against
today:

| Mode | New | Today |
|---|---|---|
| ack-1f | -4.1 / 1.7 / 0.9 / 1.5 | -4.1 / 1.7 / 1.0 / 1.6 |
| n10-ack-4f | -8.7 / -2.6 / -3.2 / -2.8 | -8.9 / -2.6 / -3.1 / -2.8 |
| n4-ack-2f | -4.4 / 3.2 / 5.9 / 3.8 | -4.4 / 3.4 / 5.9 / 3.7 |
| qpsk-r1/2, w48-16qam-r1/2 | tie | |

- On mpp and mpd, n10's own header is now the limit. With timing from the
  front and no header read, n10 reaches -4.0 / -3.2. A stronger n10
  header is a later gain the front makes visible.
- Preamble repeats stay at 8. With 4, n10 lost some fading cells (mpp -4
  fail rate 0.090 to 0.103); with 2, far too many.
- Not chosen: a universal 20-bit OFDM header. It decoded, with polar SCL
  L32 0.5-0.7 dB off the bound, but cost +0.6 s a burst against +0.32 s.

### Without the front, in a session (CAP_NOFRONT)

A station that sets `CAP_NOFRONT` in its CONNECT or CONNECT_ACK lets its
peer leave the front off the OFDM bursts of that session, 0.32 s saved on
each. HF stations set it by default.

- Each direction goes by the receiving station's bit, so the two can differ.
- The station that set it also runs the band searches, every band, until the
  session ends. A CPU-constrained one can leave the bit off ("Drop fronts in
  sessions", `--no-drop-fronts`), and its peer keeps the fronts.
- Floor bursts always keep their fronts. So do the session frames (CONNECT,
  DISC and their answers), broadcast, CQ and ID.
- Single-carrier bursts leave theirs off too, but for the two
  slowest modes of each width (`sc24`, `sc5`). Such a burst is found by its opening word and the word's
  repeat 60 ms on, near the CFO of the peer's last burst
  (`singlecarrier.find_words`, `Receiver.words_cfo`).
- A station told to follow other stations' sessions (a choice in the monitor),
  out of a session or call of its own, and `data2g-monitor` always, look for all of these too: they follow sessions they are not in. No CFO is
  known then, so both widths' words are looked for over the front's +-150 Hz
  (`Receiver.words_wide`, `Engine::set_follow`), whatever the station's own
  single-carrier setting. In a session of its own a station listens as above.
- With or without is the sender's choice, burst by burst: the receiver looks
  for fronts all the time, session or not. A repeat of a single-carrier burst
  that got no answer has its front, in case the words are what went unheard.

## 5. Floor bursts

On air: `C` (0.64 s), the floor header (24 symbols, 0.96 s), then the
burst's control and data rows with no sync or header rows of their own.
Dup bursts add `C'` and the header again 2.5 s after the burst's start
(1.6 s), inside the rows.

On c16r25 the head is on the burst's own grid and its phase runs on into
the burst, so once the header is read its 40 symbols are known tones
(#597, `cpm.known_rows`). A dup burst's second copy is too.

- `cpm.refine` scores them with the burst's first rows.
- `cpm.dd_metric` takes the whole head ahead of a window that reaches the
  burst's first row.
- Neither applies when the head started before the audio held
  (`cpm.head_rows`), nor to the other grids, whose symbols aren't the head's.

Floor header, 12 info bits + CRC-8 on 24 symbols of the 16-tone grid:

| Bits | Field |
|---|---|
| 2 | version: 0 for 1.0; 3 reserved as an escape |
| 4 | mode: the 9 CPM modes, 14 a Hand call, 15 CONNECT, the rest reserved |
| 4 | n_data (0..8); the callee hash under CONNECT; the payload format under a Hand call |
| 1 | dup: duplicated control and the second header copy |
| 1 | reserved, 0 |

- Mode 14 is a Hand call (#504, `data2g/handcall.py`): no CPM mode's burst.
  A payload of `front.CALL_SYMS[n_data]` symbols on the same 16 tones follows
  (81 for format 0, 41 for 1, the rest reserved), and `dup` puts `C'` and the
  header inside it where a dup burst has them.
- The code is a fixed binary linear code of 20 bits on 96 bits (Gray onto
  24 tones). It is read with its front, over the 2^12 words whose CRC is
  right (section 7a). Until 2026-12-15 it was read alone, by exhaustive
  symbol-wise ML over 2^20 words, then the CRC checked; the numbers here
  are that read's.
  - That matched the random-codebook bound exactly (-15.3 / -8.4 / -12.0
    / -12.6).
  - Polar SCL lost 0.5-1.5 dB to bit LLRs on 16 tones.
  - Cost: about 24M additions a read; noise prompts 0.003 reads/s.
- Header bits are expensive: each 8 bits cost 0.4-1.5 dB, and CRC-8 beat
  CRC-12 and CRC-16 everywhere. So 12 bits.
- The code is the seeded random one (`front.FLOOR_CODE_SEED`, 375 + 20:
  `front_floor._lin_tones`'s), frozen with the 1.0 format on 2026-12-09
  as `codes_data/floor_header_code.npy` (a file, since numpy does not
  promise the seed's stream to later versions).
  It began as a placeholder for a searched code. Two searches found none
  ahead of it:
  - `scripts/design_floor_header.py` on minimum symbol weight (16 against
    the seed's 14): no gain at 3000 words a point.
  - `scripts/floor_code_study.py` on the union bound at the header's 10%
    points, binary linear and GF(16)-linear (d_min up to 17): the bound
    moved 0.2%. Paired Monte Carlo on synthetic tone energies (8000
    trials a point, seeds 394000..401999; AWGN, Rayleigh per symbol, 1 Hz
    Rayleigh): every candidate within 0.05 dB of the seed at the 10%
    points and 0.08 dB at the 1% points, no paired difference past 1.9 SE
    in 39. A control on 22 symbols lost 0.28-0.51 dB.

End to end, the burst's own sync removed (control codeword decoded, seeds
375000..375299; mpg moves about 1 dB between fading draws at 300 trials):

| | Today | Head | Head + second copy |
|---|---|---|---|
| c16r25 | -12.9 / -5.8 / -8.7 / -8.6 | -12.7 / -5.1 / -8.9 / -8.7 | -12.7 / -6.0 / -9.0 / -8.8 |
| c8w50 | -14.1 / -5.7 / -8.9 / -9.0 | -13.9 / -5.4 / -9.0 / -9.0 | -13.9 / -6.9 / -9.2 / -9.1 |
| c16r25, dup | -14.3 / -8.9 / -11.1 / -12.1 | -14.2 / -6.8 / -12.1 / -12.1 | -14.2 / -9.2 / -12.5 / -12.4 |
| c8w50, dup | -14.3 / -7.3 / -12.0 / -12.1 | -14.3 / -7.2 / -11.4 / -12.2 | -14.3 / -10.3 / -12.7 / -12.5 |

- With one control the control codeword binds, and the second copy buys
  0.1-1.5 dB. With dup the lock binds, and it buys 2.4-3.1 dB on mpg. So
  the copy rides dup: no new bit, and the receiver asks for it with
  `T_DUPCTL` as now.
- Sync and header airtime: head 1.6 s, against today's 1.36 s (c16r25),
  1.84 (c8w50), 1.20 (c8r50). Dup adds 1.6 s.
- Lock timing:
  - First lock after the head: 1.6 s, against today's 0.72-1.12 s.
  - Second copy: 4.1 s, against today's late lock at 3.6-4.3 s.

## 5a. The 200 Hz head (#508)

A head for waveforms a later release may send in a 200 Hz band-plan
segment, so that a 1.0 station can recognise one. 1.0 scans for it and
reads it, and never sends it. Every mode under it is reserved.

On air: `N` (0.96 s), then the floor header's 12-bit word and CRC-8 on 32
symbols of the same 7 tones (1.28 s). 2.24 s in all.

- `N` is `front.NARROW`, from `scripts/front200_search.py --no-runs --tones
  7 --symbols 24`. Within +-150 Hz it matches itself at another placement
  on at most 4 of 24 symbols, and `C` or `C'` on at most 3 of 16.
- The whole head is sent half a bin (`NARROW_OFFSET_HZ`, 12.5 Hz) above
  those tones, so it centres on 1487.5 Hz as `C` does. The scan's
  quarter-bin CFO steps hold that placement, so it costs the receiver
  nothing, and its reach still covers +-150 Hz. The CFO reported for a head
  is the sender's, the offset taken off.
- Header code: symbol j's tone is 4 plus the sum, mod 7, of the word's set
  bits' entries in column j of a 20 x 32 table of 0..6. The table is
  `codes_data/narrow_header_code.npy`, a seeded draw and on-air format. It
  is level with a random codebook (`scripts/front200_code.py`: within 0.04
  dB at the 10% points).
- It is read whole, as the floor head is (section 7a): `N`'s 24 symbols and
  the header's 32 summed for each of the 4096 words whose CRC is right, at
  the placement found, then over 16 (`NARROW_COARSE_LLR`) again where they
  fit best. The best word must score 36 (`NARROW_LLR`) and lead the next by
  12 (`NARROW_MARGIN`).
- The margin is there for FSK data on the head's own tones. Such data
  scores up to 47 by chance matches, where noise reached 32 in 155 h. But
  it leads the next word by a median 5, and a real head of the same score
  by 17. Without the margin the score gate would have to be 40, which costs
  0.1 dB on AWGN and 0.1 to 0.35 on MPG.
- Every mode under it states a hold (section 6): BUSY until then.

Measured (2026-12-16, `scripts/front200_rx.py`):

- Streamed through `Receiver`, native, 10% points: -16.3 / -8.1 / -12.9 /
  -14.0 (400 trials a point, seeds 375000..375399; the floor header read
  over 2^20 words, the same seeds: -15.6 / -8.4 / -12.1 / -12.8), and -16.3
  / -8.0 / -12.8 / -14.2 on 1000 others (376000..376999).
- False accepts, counted, not estimated: 4.5e-6/s on 6.25 Hz FSK at 20 dB
  (5 in 1105920 s), none on random data on the head's own tones (1117440
  s), noise (558720 s) or 815094 s of recordings. The target is 1e-5/s.
- Pi (minstrel: Raspberry Pi Compute Module 4 Rev 1.1, `data2g-bench-rx
  --threads 2`, without and with the 200 Hz head, both with section 7a's
  read):
  - Listening on noise, all bands, 25 alternating runs of 60 s: median 1.82%
    and 1.91% of a core, worst feed 12.0 and 17.5 ms.
  - One read of the head (`--headers`): 1.7 ms. The floor head's is 1.2 ms.

## 6. Extensibility

- An unknown OFDM waveform uses a reserved pattern (`F4`..`F7`). A 1.0
  receiver knows something is on air and holds off, but not for how long
  (energy BUSY).
- Floor bursts and the 200 Hz head carry the version in the clear and
  reserved mode values, and a head 1.0 doesn't know says how long to stay
  off the channel: the hold, below.
- A waveform for a 200 Hz segment can open with `N` (section 5a), whose
  header names its mode.
- What this does not give: a duration for an unknown OFDM waveform. That
  needed the universal 20-bit header (section 4), and was traded away for
  0.3 s a burst.

### The hold (#507)

On-air format, frozen with 1.0. A floor or 200 Hz head that reads but whose
mode or version 1.0 doesn't know states a time in its six low bits
(`n_data`, `dup`, `reserved`), most significant first. 1.0 holds BUSY until
then, counted from the head's first sample. It never sends such a head.

| Version | Mode | What 1.0 does |
|---|---|---|
| 0 | 0..8, 15 | its own burst (a length or bit it doesn't know: nothing, energy BUSY) |
| 0 | 14 | nothing: #504's Hand call |
| 0 | 9..13, and any under the 200 Hz head | hold |
| 1, 2 | any | hold |
| 3 | any | nothing: the escape, for a header whose low bits mean something else |

- The time is `HOLD_S[i]` = 0.5 x 240^(i / 63) s: 0.5 to 120 s, 9% a step. A
  sender takes the first entry that covers it. It may cover a reply slot or
  a gap, not only the burst.
- It is BUSY to the host, and it holds queued KISS and broadcast bursts to
  its end: the `--kiss-busy-limit` is for a BUSY that may be stuck, and a hold
  ends by itself. A session's own bursts still go, so a wrong hold can't
  stall or drop one. Nothing else: no lock, no event for the host.
- The latest end wins. The hold outlasts a burst of our own.
- Read from the head's own copy only. A floor head's word must also lead the
  next by 12 (`HOLD_MARGIN`), as a 200 Hz one's does. A front alone can score
  as a whole head, and then any of the 4096 words wins: a faded header, or a
  pre-1.0 station's c16r25 burst, whose front is the same. In 40 h of
  recordings such words led by 0 to 10 and the heads really sent by 29 and
  more. It costs 0.1 to 0.35 dB: 10% points -15.7 / -8.2 / -11.9 / -13.1
  (600 trials).
- False holds (`scripts/hold_study.py`, the receiver as built): none in 100 h
  of noise; 2 in 250 h of FSK data on the heads' own tones and finer grids at
  20 dB (2 and 6 s long); none in 35 h of 1.0's own data; 1 of 19 s in 298 h
  of recordings. None from 26400 real floor bursts near their floor.

## 7. What goes away, what stays

Goes:
- per-band preamble search (`sync.StreamDetector` per band)
- CPM front and mid searches per grid (`cpm.find`, `find_mid` and their
  coarse tracks), but for c32r62's mid search (section 2)
- the floor bursts' own fronts, header copies and mid blocks

Stays, unchanged unless measured otherwise:
- OFDM preambles and headers, and the header copy frames on `w` and `w48`
- the expected-reply priming (`prime_lock` and friends), CW ID, nods,
  sounding

Open: `modem.find_copy` (an OFDM burst found from its pilots and header
copy once its head has faded). Without it, a burst whose front fades is
lost. Keep or drop by its own measurement.

## 7a. Reading the floor head whole (2026-12-15)

TLDR: the receiver scores a floor front and its header together, over the 4096 words whose CRC is right, and gates on that one score. The read is far cheaper, and a head is found 0.1 to 1.3 dB lower. Sessions carry no more data for it, because the control codeword fails first. No change on air.

Before, a front had to clear its own gates (share 0.092, LLR 10), then the best of the header code's 2^20 words had to pass its CRC-8. Now (`front.read_floor_head`):

- The front's gates are loose (0.078 and 6) and only pick what is worth reading.
- The tone LLRs of the front's 16 symbols and the header's 24 are summed for each word. The best word must score 29 (`FLOOR_LLR`), or 18 in an expected reply's window (`PRIME_THR`).
- It must also lead the next word by 8 (`FLOOR_MARGIN`), or 4 in that window (`PRIME_MARGIN`) (#518). A front can clear the score by itself, and if its header faded any word wins, 4% of them a header 1.0 sends: a lock on a burst that isn't there, 23 s long in the median and up to 115 s. Of 12000 fronts with only noise after them, 834 locked without the margin and 4 with it (556 and 32 in the window). It costs 0.3% of real locks (0.9% in the window; `scripts/floor_lock_study.py`). Streamed (`front_rx_study valid`, 300 a cell), a header is received 0.06 to 0.23 dB higher at 10% failure than in the table below, and its control codeword decoded within 0.05.
- The head is first read where the coarse search put it. Only over 16 (`COARSE_LLR`) is the placement refined, on the word's 40 symbols, and the head read again (`front.fit_floor_head`). Refining every candidate first took 15 to 18 ms each on a Pi 4 and raised idle listening by a quarter.
- All 4096 words compete, then the winner must be a header this version sends. A newer station's header wins as itself and locks nothing: 1 of 6000 was misread, at mpp -18 dB.
- A Hand call's header (mode 14, formats 0 and 1) is one this version sends, and is read the same way under the same gate. It locks only where calls are listened for (`floor_lock`'s `calls`), and never in an expected reply's window.
- A dup burst's second copy adds its own 40 symbols.
- A stream reads a front's own copy once, then both copies when the second could be in. Before, it read again on every hop in between.

Measured:

- False locks: none from noise (100 h) or other modes' signals (80 h); the top scores were 25.7 and 22.6 (`scripts/floor_lock_study.py`). None in `front_rx_study hold` (160 sources a kind).
- Streamed, blind (`front_rx_study valid`, 300 a cell, average power, 10% points), header received | control decoded, before -> now:

  | | awgn | mpg | mps | mpa | mpp | mpd |
  |---|---|---|---|---|---|---|
  | fsk16r25-r1/2, header | -14.7 -> -15.7 | -7.6 -> -8.4 | -10.2 -> -10.6 | -10.0 -> -10.7 | -10.9 -> -12.2 | -12.4 -> -13.1 |
  | fsk16r25-r1/2, control | -12.6 -> -12.6 | -4.6 -> -4.8 | -7.0 -> -7.4 | -8.0 -> -8.2 | -9.0 -> -9.1 | -8.9 -> -8.9 |
  | fsk8w50-r1/2, header | -14.6 -> -15.4 | -6.7 -> -7.4 | -10.1 -> -10.2 | -10.2 -> -10.8 | -11.1 -> -12.2 | -12.0 -> -12.6 |
  | fsk8w50-r1/2, control | -13.7 -> -13.7 | -5.4 -> -5.8 | -7.6 -> -7.6 | -8.4 -> -8.6 | -9.8 -> -10.0 | -9.4 -> -9.5 |

- Sessions (paired loss study, PEP 5, `shift+cpm`, 64 seeds x 600 s, seeds 2700..2763, with looser gates than these: 2 for the front's LLR, 27.5 for the lock): floor bursts missed 1016 -> 819 of about 11000. Throughput: mpg -16 +3.4% (SE 8.3), -14 -5.2 (2.5), -12 +1.1 (1.9), -10 +0.3 (0.4), mpp -16 +0.1 (1.3), mps -16 +1.3 (3.4). Replies already have a primed slot, and short ones go as nods.
- Headroom left: a coherent score on top gained another 0 to 0.6 dB of lock. The control codeword has to improve before any of this shows.

- Raspberry Pi Compute Module 4 Rev 1.1 (2026-12-16, schedutil, generic aarch64 build). Reads are the best of 3 runs on 1 thread; listening is the median of 10 alternating rounds of 60 s of noise (`data2g-bench-rx --threads 4 --listen 60 --engine`, and `--expect 1`: a reply expected every 8 s):

  | | Before | Now |
  |---|---|---|
  | A front that isn't a head: read by its own copy, then by both | 97 ms | 4.4 ms |
  | An expected reply's window (`prime_lock`) | 233 ms | 29 ms |
  | Listening, idle | 1.76% of a core | 1.88% |
  | Listening, replies expected | 3.12% | 2.19% |
  | Slowest 20 ms feed, replies expected | 125 ms | 31 ms |

  Part of the window's gain is separate from the new read, and in C++ only. The window is searched at many start
  times, and starts a whole symbol apart cover nearly the same symbols. Each symbol's FFT is now done once and
  reused, not redone for every start.

## 8. Versions

- PHY: no bump of its own. `next` opened with `PROTOCOL_VERSION` HF 16,
  and that covers every incompatible change on the branch (the user,
  2026-11-29). Its history note gains a line for the front.
- ARQ session `VERSION`: unchanged. `CAP_NOFRONT` is an ignorable caps
  bit; a peer that doesn't know it never drops its fronts.
- FM: no fronts, by assumption (2026-11-29). The FM profile has no CPM
  modes and listens cheaply already (a narrow CFO search, no CPM tracks),
  so a front would buy it little. Study it before final integration.

## 8a. Measured under the switch (2026-11-29, PR #378; Python both arms unless marked)

- Streamed false locks (`scripts/front_rx_study.py hold`, 384 sources):
  - With the front: 0 headers, 0 s busy.
  - Without: 67 headers, 34.8 s busy.
- Streamed real bursts: OFDM within 0.4 dB. Floor within 0.6 dB, but mpg
  single-control 1.1-1.8 dB behind.
- Paired loss study (`scripts/loss_study.py --policy shift+cpm`, PEP 5, 24
  seeds x 600 s, seeds 375..398, front priming in, outcome model not
  retrained): the front arm is behind in every cell, by 5-15%:

  | cell | awgn -14 | -8 | 0 | mpg -12 | -8 | -4 | 0 | mpp -12 | -8 | -4 | 0 | mpd -10 | -4 |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|---|
  | % | -12.2 | -7.7 | -5.1 | -14.7 | -7.1 | -9.2 | -10.8 | -13.8 | -9.3 | -7.4 | -5.7 | -8.3 | -6.0 |

  - Airtime: at awgn 0 the same bursts are sent and none lost; 5% fewer
    data codewords fit. That is the OFDM front's 0.32 s a burst; ack-1f
    grows 0.64 -> 0.96 s.
  - Floor misses: at mpg -12, fsk16r25-r1/2 missed 29 of 368 bursts,
    against 4 of 291. These are control-only bursts (polls, acks), which
    dup never covers, so leaving mpg to dup leaves them out.

- Variants on the same 24 seeds (front arm vs today, %; cells awgn -14 /
  -8 / 0, mpg -12 / -8 / -4 / 0, mpp -12 / -8 / -4 / 0, mpd -10 / -4):

  | variant | awgn | mpg | mpp | mpd |
  |---|---|---|---|---|
  | default (16-symbol front, copy on dup) | -12.2 / -7.7 / -5.1 | -14.7 / -7.1 / -9.2 / -10.8 | -13.8 / -9.3 / -7.4 / -5.7 | -8.3 / -6.0 |
  | 8-symbol OFDM front | -14.6 / -10.0 / -2.9 | -16.7 / -13.0 / -11.4 / -7.6 | -15.0 / -8.5 / -5.5 / -5.3 | -13.1 / -5.9 |
  | copy on control-only floor bursts | -23.2 / -7.7 / -5.1 | -26.0 / -10.2 / -10.4 / -10.4 | -29.4 / -7.8 / -7.4 / -5.7 | -23.8 / -6.0 |
  | CAP_NOFRONT in sessions | -8.9 / -3.4 / -1.3 | -13.5 / -9.3 / -6.5 / -3.8 | -15.9 / -7.5 / -6.2 / -3.2 | -12.0 / -7.4 |

  - The 8-symbol front and the control-only copy are not safe: each costs
    more than it saves. Both are dropped.
  - CAP_NOFRONT against the default front: +3.8 / +4.7 / +4.0, +1.4 / -2.4 /
    +3.0 / +7.8, -2.4 / +1.9 / +1.2 / +2.8, -4.1 / -1.5. It recovers most of
    the OFDM airtime.
  - What is left against today is mostly at the floor (-9 to -16% in the
    -10 to -14 dB cells). Those cells run on the floor head, and the outcome
    model has not been retrained for it.

- Current configuration (2026-11-29): the front with CAP_NOFRONT, the c32r62
  light front (DATA2G_FRONT_LIGHT=c32r62: a family pattern, then c32r62's own
  burst less its front block), the OFDM rescues (a failed front read tries the
  band's header search and copy lock; a suspect header stands, as in
  receive_any), and priming for floor and light grids. Paired against today,
  24 seeds x 600 s, PEP 5, 22 cells, %:

  | cell | % | cell | % | cell | % |
  |---|---|---|---|---|---|
  | awgn -14 | -4.0 | mpp -12 | -1.1 | nvis-d -6 | +13.4 |
  | awgn -8 | -4.4 | mpp -8 | +8.7 | nvis-d 0 | -3.4 |
  | awgn 0 | -1.3 | mpp -4 | -0.8 | nvis-d +6 | -4.8 |
  | mpg -12 | -4.4 | mpp 0 | -0.7 | lowlat-d 0 | +6.3 |
  | mpg -8 | +5.0 | mpd -10 | +2.9 | lowlat-d +8 | +0.6 |
  | mpg -4 | -2.1 | mpd -4 | -1.2 | hilat-m 0 | -0.6 |
  | mpg 0 | -2.3 | hilat-d +4 | +1.6 | hilat-m +8 | -1.2 |
  | | | hilat-d +12 | +2.8 | | |

  The steps that got here, each paired against the one before:
  - The rescues: hilat-m +8 went from -43% to -18%, lowlat-d +8 from -46% to
    -28%. Fast fading needs the header search's alternatives and the copy lock.
  - The suspect-header fix: hilat-m +8 +20.9%, lowlat-d +8 +38.0%.
  - The light front: up to +17% on floor and severe cells. It cost mpg -12
    and mpp -12 until priming covered it (+32.7% and +26.4%).

- Native both arms (2026-11-29, `tools/with_native.py`, same cells and seeds;
  `runs/front_loss_native_{on,off}.csv`): the front against today matches
  the Python pairing to within its noise in every cell (awgn -4.0 / -5.5 /
  -1.3, mpg -5.8 / +5.0 / -2.7 / -2.7, mpp -1.3 / +8.5 / -2.4 / -0.7, mpd
  +2.9 / -1.1, nvis-d +13.6 / -1.4 / -0.2, lowlat-d +6.2 / +0.1, hilat-m
  +0.4 / -1.3, hilat-d +1.6 / +2.8). Native against Python on the same arm:
  0.0% in most cells; the rest (nvis-d 0 / +6, lowlat-d +8, up to 5%) move
  with the arm, the native single-precision phi.
- Pi (2026-11-29, minstrel: Raspberry Pi Compute Module 4 Rev 1.1, 1.8 GB;
  `data2g-bench-rx` at e6d86b0, 3 alternating rounds, front off and on):
  - Idle listening (`--listen 60`, the engine's set and all modes): 3.8-5.3%
    of a core with the front, against 34-44% today. p99 per 20 ms feed
    9-13 ms against 94-144 ms, max 32-45 ms against 131-218 ms.
  - Burst end to payload (10 paired bursts: 9-slot floor and light, 8-28
    codeword OFDM; median of rounds, 1 thread): floor and light within 2%
    of today (fsk16r25 9 slots 488 / 474 ms, fsk8w50 534 / 540, fsk32r62
    212 / 209). OFDM faster, its header read now done at the front: n10
    8 cw 34 / 99 ms, qpsk 16 cw 101 / 179, w48 28 cw 177 / 262.
  - The front's acquisition (scan and lock) runs while the burst arrives:
    floor 190-220 ms, c32r62 60-68 ms, OFDM 34-71 ms.
  - The board's first files in a run are slow (bimodal, as before): with 2
    threads the c16r25 files ran 650 ms first in the order and 364-372 ms
    last, today's 373-400.
- Streamed receiver on the severe presets (`front_rx_study valid`, 50 trials a
  cell, the light front on): CPM decoded 10% points within 0.5 dB of today on
  all four presets. fsk32r62-r1/2's light front locks 3.6-4.0 dB later than
  its own front did, but still 5-7 dB under its decode point. OFDM modes never
  reach their 10% points on these presets within the harness's +4 dB grid;
  the loss study's +8 / +12 cells cover them.

- Under the front (2026-11-29, `front-impl`):
  - Sensing: the detectors run only while the block energy's mean over
    `PRESENCE_S` stands over its floor, the 5th percentile of those window
    means (`Receiver.SENSE_GATE_DB` 0.4 dB full band, `CORE_GATE_DB` 0.85 dB
    in 1250-1750 Hz, about 4 SD of the window mean on noise; floor after
    `FLOOR_MIN_BLOCKS` 50). When the gate opens, the detectors and combs skip
    to the newest audio (`Receiver.REOPEN_BACK`, their noise levels kept) and
    are fed in real time; the readings fold what has come in since, from
    `PRESENCE_MIN_M` frames up to `PRESENCE_S` (#384). Streamed
    `scripts/front_sense_study.py` (10 seeds from 375, bursts joined 3 s in):
    OFDM data2g_on_air unchanged within noise; c16r25 matches today (awgn
    -12: 0.94 / 0.94); noise alone 0.002 / 0.002.
  - Sensing CPU, CM4 (minstrel, Raspberry Pi Compute Module 4 Rev 1.1;
    `data2g-bench-rx --listen 60 --sense`, 6 alternating rounds, engine
    bands and all bands): 3.1-3.4% of a core (one round 4.9%), p99 feed
    7-8 ms, max 23-25 ms; today 60-63%, p99 162-172 ms, max 198-279 ms. Sense
    off with the front: 3.2-3.5%. A first gate (floor from single blocks, no
    skip) opened ~12% of the time on white noise and cost 20% of a core with
    2.7 s feeds. Python skips on reopening as native does (front_sense_study:
    every cell within 0.03 of native-only skip).
  - Sensing with another signal (CM4, `--qrm DB`: a 1500 Hz carrier 10 s on /
    10 s off, 4 rounds, today / front): -10 dB 63-64% / 39-40% of a core;
    0 dB 76-77% / 44%; +10 dB 82-85% / 44-45%. p99 feed 171-262 ms / 145-162
    ms; but the worst feed 0.26-1.0 s / 1.38-1.42 s, once per reopening (1.75 s
    of statistics rebuilt in one feed): #384. Skipping to the newest audio
    instead (#384; b5d0fd4 + the change, front only): 33-40% of a core, p99
    147-181 ms, worst feed 0.33-0.46 s (master b5d0fd4: 1.41-1.97 s).
    front_sense_study against b5d0fd4 (10 seeds from 375): every cell within
    0.03, noise alone 0.001 / 0.001.
  - Lengths: `modes.burst_seconds(..., front=True)`, `slots_for` and the
    session's airtime count the front, unless the peer sent CAP_NOFRONT.
  - DISC: `DISC_BUDGET_S` stays 29 s (BPQ32's 30 s ABORT, #215), so two
    tries on ROBUST_FAST and the default ladder.
  - Supersede: a later front lock replaces an unconfirmed OFDM pending lock
    if it is CPM, the pending one is suspect, or it scores `SUPERSEDE_MARGIN`
    better; with band_search, today's band search.
  - Level: the front's envelope peak equals the burst's, so the OFDM part
    goes out at today's level (within 1e-6). `peak_db` is measured on the
    burst without its front; the OFDM rows equal today's, CPM rows move by
    up to 0.16 dB (`MODE_PEAK_DB_FRONT`).

- Outcome model (2026-11-30): retrained under the front, `fronts_lcb05`
  (`docs/outcome-training-data.md`). Against nextd_lcb025, both under the
  front, on untouched seeds 6000-6023: mean +2.4% over 36 cells, awgn -14
  +22%, hilat-d +20 +16%, lowlat-d 0 +10%; dips awgn -8 -4%, mpg -4 -5%,
  mpg +10 -3%. Codeword failure as run 10.0% against 10.7%.

- After the switch's removal (2026-11-30, `runs/front_measure/`; today is
  061bd8f with `DATA2G_FRONT=0`):
  - PEP-fair floors (`front_rx_study valid`, `DATA2G_PEP_REF_DB=5`, 100 a
    cell), decoded 10% points today -> front: within 0.7 dB on awgn, mpp and
    mpd for fsk16r25-r1/2, fsk8w50-r1/2 and fsk32r62-r1/2; mpg behind,
    fsk16r25 -11.0 -> -10.4, fsk8w50 -12.3 -> -10.0 (received 3-4 dB later on
    mpg, as at average power). fsk32r62's light front is received 4 dB later
    on fading, decoded the same.
  - Joined partway (`scripts/front_join_study.py`, 100 a cell, awgn -8 / mpp
    -6, locked and control decoded): a single-control floor burst joined 0.5
    s or more in is lost (0.00-0.10, today 0.71-1.00 up to 2 s, 0.53-0.79 at 3
    s: its two header copies and mid block); a dup burst is read from its mid
    front up to 2 s in (1.00, today 0.80-1.00), and lost at 3 s (today
    0.59-0.79).
  - CAP_NOFRONT in 500 Hz sessions (`--cap 0`, `fronts_lcb05`, 24 seeds from
    8000, `DATA2G_STUDY_NOFRONT=0` for off): dropping the fronts gains +4% to
    +16% in every cell (awgn +10 +16.4%, mpd 0 +9.6%, mpp 0 +10.7%), despite
    the in-session band search's n10/n4 MPD loss (#383).
  - FM: `fm_rx_study base` at HEAD and at the branch's base (ee34886) wrote
    identical CSVs: FM is untouched.
  - Outcome model: lowlat-d +10 -18.6% (SE 6.3%, 48 seeds from 7000) against
    nextd_lcb025: #385.

## 9. Not measured yet

- The floor header code on air. It is frozen (section 5); what is
  unmeasured is its read rate on real paths.
- The wide (toolbox) CPM grids have no front: #386.

## 10. Implementation order, if approved

1. Python, behind a study switch (on by default 2026-11-29, removed 2026-11-30). Front TX, the
   detector with its second stage, the receive paths in sections 4 and 5,
   and the floor header code search.
2. Streamed false-lock and receiver-state harness runs.
3. Native port of the detector and both receive paths; parity tests;
   `tools/build_native.sh --test`.
4. Pi bench, then the paired loss study.
5. Make it the default: the history note under `next`'s protocol 16, generated tables, retrain.
