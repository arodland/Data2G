# Data2G ARQ protocol

Status: the spec. Approved 2026-09-24, with the state-agreement rules of §2 and §10 added at review. Written
before the code as one step of the gear-shifter plan; the "As built" notes record where the code went
further.

TLDR: a connected, half-duplex, turn-based ARQ. Both directions use one burst format:
a control word first, then resent codewords, then new ones.

- **Reliability:** selective repeat per codeword, with incremental-redundancy (IR) resends.
- **Mode choice:** each station's receiver recommends the other's next mode and burst size.
- **No PHY header change:** everything rides in codeword payloads; the frozen 16-bit burst
  header is untouched.
- **No silent disagreement:** whatever the two stations must agree on is either sent
  explicitly or checked by every codeword's CRC (§10).

## Code map

data2g/arq/__init__.py lists the modules and how they layer. By section (Python in
`data2g/arq/`, native in `native/core/arq/` under the same names):

| section | where |
|---|---|
| §2 codeword identity, masked CRC | `burst.py` (`ctl_mask`, `data_mask`), `phy.py` (`mask_value`) |
| §3 burst layout, §4 core word, §5 extensions | `frames.py` (`Core`, `Control`, `T_*`); `link.py` (`Station.build`, `Station.handle`) |
| §5a inline codewords | `frames.py` (`T_INLINE`, `inline_check`); `link.py` (`Station.build`, `Station._take_data`); native also `monitor/` |
| §6, §6a turns, timers, idle | `session.py` |
| §7 session frames, §7a ID frames, §7b CW ID | `frames.py` (`Connect`, `ConnectAck`, `ConnectNak`, `pack_cq`, `pack_id`); `session.py`; `engine.py`; `cwid.py` |
| §8 gear shifter | `policy.py` (`GearShifter`); `predictor.py`; `modes.py` (the recommendation code) |
| §8a T_REPLY only on change | `link.py` (`Station._reply_held`) |
| §9 host interface | `data2g/host.py` (native: `native/core/host/`) |
| §9a stream framing, compression | `frames.py` (`to_records`, `deflate`); `link.py` (`TxSide`, `RxSide`) |
| §3a primed reception | `link.py` (`Station.expect`, `_primed`, `_implausible`, `expected_modes`), `phy.py` (`ModemRx.decode_known`), `session.py` (`_primed_frame`, `expecting`), `cpm.py` (`prime_lock`), `receiver.py` (`ReplySlot`, `Receiver.expect`), `engine.py` (`_expect_reply`) |
| §3b nods | `nod.py` (`family`, `detect`, `CODEBOOK`, `NodRx`); `frames.py` (`CAP_NODS`); `link.py` (`Station._nod_of`, `_nod_fate`, `nod_family`, `nod_payload`, `nod_peer`); `session.py` (`nods`, `local_caps`, direct replies `build(nod=True)`); `engine.py` (`_watch_nods`, `_nod_feed`) |
| §10 state agreement | `link.py` (`Station._check`, the watchdog) |

## 1. Terms

- **Station roles:** the ISS (information sending station) and the IRS (information
  receiving station). Both can carry data; the roles only name who holds more.
- **Turn:** one burst by one station. Turns alternate strictly while a session is active.
- **Codeword:** the modem's unit. Each has its own CRC, and is the unit of
  acknowledgement and resend.
- **seq:** codeword sequence number, 7 bits, per direction. The window is 63
  codewords outstanding, strictly less than half the space, as selective repeat
  needs. At 64, a cumulative ACK covering the whole window aliases to base - 64
  (found in linksim, 2026-09-24).

## 2. Session identity and codeword identity (zero overhead)

- **Masked CRC:** inside a session, each codeword's payload CRC is XORed with a mask,
  hash(caller, callee, 16-bit nonce, direction, seq). Control codewords use seq = 128 +
  burst seq.
- **Compression in the identity (2026-10):** a deflated data codeword (`T_COMP`, §9a)
  hashes direction + 2 in place of its direction (`link.data_mask(..., comp=True)`).
  The flag rides only in the control word, which no data CRC covers. A control
  accepted by CRC with a flipped bit (a 2^-16 false accept) used to deliver deflate as
  raw bytes, or raw as deflate. Now that codeword fails its CRC and is resent. A wrong
  belief that persists (the receiver keeps flags for resends that omit them) costs
  progress until the watchdog's resync re-slices (§10).
  - Chosen over a flag bit inside the payload: zero bytes on air, and the receiver
    already knows which mask to check from `T_COMP`.
  - Chosen over checking both masks: that doubles the false-accept rate on every
    data codeword and needs two CRC checks per slot.
  - A wire change: compressed codewords from an older build fail the CRC here. The
    session version was not bumped (development rule); it must be before release.
- **Slicing in the identity (2026-10):** a data codeword also hashes its sender's
  abandon epoch (§4) mod 64, in the direction byte's top 6 bits (`epoch=`). The
  receiver checks under the last epoch it applied. A late codeword from an older
  slicing (a reordered burst) fails its CRC instead of landing in the new one.
  - No cost but the format: still one mask checked per slot, so the false-accept
    rate is unchanged. HARQ combining never spans an abandon anyway (the receiver
    drops those soft bits when it applies one), so none is lost; for the same
    reason the soft-bit key needs no epoch. Wrapping needs a burst to arrive 64
    abandons late, and each abandon takes a burst of its own.
  - Same wire change, same unbumped version.
- **Filtering:** a codeword from another session, another station, the other direction,
  or decoded under a wrong seq, compression or slicing assumption fails its CRC. It is ignored
  like noise. Stream bytes can never land in the wrong place, whatever either side
  believes.
- **Before a session:** connect frames use mask 0.
- **Undetected-error rate:** a codeword decoded under a wrong assumption passes by chance
  with probability 2^-16 (CRC-16), or 2^-32 on LDPC codewords of k >= 512.
- `codes.encode` / `decode_many` / `decode_buffer` take `crc_mask`, from
  `arq.phy.mask_value(mask_id)`.
- **Scrambler:** info bits are XORed with PN9 before encoding (`codes.scrambler`).
  Without it, zero-padded codewords were wrecked by the clipper (found running whole
  sessions through the modem, scripts/phy_session.py).
  - The seed is the codeword's burst position alone (`codes.scramble_seed`), never the
    key, so seeds differ within a burst.
  - A resend in another slot is scrambled differently. It still combines, because the
    code is linear: C(u ^ s) = C(u) ^ C(s). The receiver flips each slot's soft bits by
    its own C(s) (`codes.flip`) before adding them to the buffer, and decodes the
    buffer unscrambled (`codes.PLAIN`).
- **Plain on air (Part 97):** the mask touches only the CRC. A station without the key
  decodes any codeword, descrambles it by its slot and reads the payload, with no
  trials. That is all a promiscuous receiver needs. Only the CRC check needs the key,
  so filtering stays (§2), but meaning is never obscured (FCC 97.113(a)(4)).
- **Decode once, check each mask:** a receiver decodes a slot once (`codes.decode_raw`)
  and tries each mask it cares about as a CRC check (`codes.check`; polar: the first
  list candidate that passes). The engine asks every burst's slot 0 under the session's
  key, KISS's and mask 0: three decodes became one (polar `ack-4f`: 56 to 19 ms).
  - Until 2026-10 the seed came from the mask. Reading traffic then needed the key,
    from the CONNECT or by trying all 65536.

## 3. Burst layout (both directions)

Codewords in burst order:

1. `C` control codewords. The first is fresh (sent once, redundancy version RV0), so it
   decodes on its own. It carries the 32-bit core word (4), and any extensions follow
   it (5).
2. `K` resends, in increasing seq order: the codewords the peer's last acted-on ACK
   reported missing, oldest first.
3. New codewords, consecutive seq from the `new` extension's start seq.

The PHY header already gives the submode and the total codeword count `n_cw`. So
new = n_cw - C - K. A burst with nothing to send is just its control codewords: that
is the "ACK burst".

**Codeword size:** the smallest submodes carry 4 bytes (the polar ACK modes). So the
core word is exactly 32 bits, and extensions use more codewords only when needed. On
large-codeword modes (46-396 B) the control codeword's spare bytes carry the
extensions, so C = 1. They can also carry the last data codeword of a write (§5a).

## 3a. Primed reception (receive only, 2026-10)

A station waiting for its peer's burst knows much of it: when it should start, what its
control will say, which modes it may come in. At the bottom of the ladder the CPM control
codeword and the CPM lock fail before the data does (forced fsk16r25-r1/3 sessions died on
them at awgn -19, mpp/mpd -17), so the receiver uses what it knows there. Nothing on air
changes; `DATA2G_PRIME=0` (`link.PRIME`) turns all of it off for A/B runs. Adapted from
ion-hf's primed reception (docs/net.md "Primed reception"; its author relicensed the code
for Data2G).

- **Primed controls** (`Station.expect`, `ModemRx.decode_known`). A control codeword that
  fails blind, as an `ARQ_DUP` pair and pinned on its padding (§3), is decoded again under
  each of up to `PRIME_TRIES` (6) hypotheses, likeliest first: a whole expected control
  stream and the bits of it known. Polar codewords only (CPM's control, the ACK and polar
  modes): their known bits are frozen (`codes.decode_raw_pinned`). An LDPC control gained
  0.0-0.3 dB at code level over its padding estimate, under a 16-bit CRC: not primed.
  - A hypothesis pays only when nearly every bit is known (a CPM control's 10% point moves
    2-5 dB with 7 bits unknown, under 1 dB with 50), and bits sitting late in the payload
    (weak polar positions) cost most: 13 unknown core bits cost 0.2 dB, the 6 of `T_REPLY`'s
    value 1.1-1.8 dB. So each is a whole control, built from my state and the peer's last
    control of the same kind (data or control only):
    - core: frame type (a caller's control-only burst may be a poll), `C-1` (CPM: 1; an
      OFDM control-only burst: its codeword count), burst seq (the peer's last + 1; unknown
      after my timeout or for a caller's poll), acted-on (my latest burst; a poll may act on
      the one before), `cum` (my `next` if nothing of mine is outstanding, else the bits all
      of `[base, next]` agree on), reply-lost (0; unknown if my latest
      went again, or for a control-only answer after my timeout), K (data: from
      what my latest ACK reported missing), recommend unknown, size hint as last time.
    - TLVs: the last control's `T_CHAT`, `T_DUPCTL`, and `T_BUFFER` (value unknown), with
      `T_REPLY` omitted as unchanged (kept unconditionally across bursts, §8a); data: `T_NEW`
      at the peer's next seq, `T_RV` sized for K (values unknown), `T_DRAINED` as last time.
      Before any peer control: the gear shifter's (`T_REPLY` value unknown, `T_DUPCTL`).
    - The ways it may differ, in order: what arrived of my data (everything; a gap with a
      1-byte bitmap; a gap without), K and K+1 and 0 resends, then each with `T_DUPCTL` the
      other way, then `T_REPLY` changed (value unknown) or cleared (empty, only when the peer
      currently holds a reply recommendation). Before any peer control, the bare form without
      `T_REPLY` or `T_DUPCTL` is also tried. A callee whose header matches the caller's last
      burst tries that burst's control second (the caller repeated: my reply was lost).
  - Hit rates at the floor cells (shift+cpm sessions, the hypothesis' known bits all right):
    80-94% of controls within 9 tries, 76-81% within 6.
  - Accepted only if the masked CRC passes on one of the polar list's first
    `PRIMED_PATHS` (4) paths, its codeword scores at least `PRIMED_SCORE` (10) nats over
    random bits (`codes.score`), it is well-formed (`_check`), and it agrees with my state
    (`_implausible`: acted-on resolves, `cum` in `[base, next]`, an abandon at my
    cumulative). A blind control saying otherwise fails the session (§10); a primed one is
    only dropped. Then `rx_primed` counts it.
  - The score clips polar soft bits to ±`codes.SCORE_POLAR_CAP` (4), so a few confidently
    wrong bits (an echo past a CPM symbol) cannot veto a right codeword. Under a
    one-symbol echo as strong as the direct path (8 dB per tone), 22% of CRC-right primed
    controls scored 10 uncapped and 47% capped. The noise bound is unchanged (noise passes
    scoring 10: 44/305 and 24/328 at every cap). A related codeword is still rejected
    when over ~17% of its bits differ: polar controls' neighbours were 20% or more away,
    high-rate LDPC's 3.7%, so LDPC is not clipped (issue #342).
- **Connect frames** (`Session._primed_frame`). A caller waiting for its CONNECT_ACK knows
  all of it but the callee's cap, t_turn, caps and req: tried with defaults/mine, then unknown. A
  listener knows over a third of a CONNECT (the version, its own base-40 callsign), then a cap,
  t_turn, caps and req like its own: two tries. A forged CONNECT also has to unpack its caller's
  54-bit base-40 value under 40^10 (about 55% of random 54-bit values reject). At the forced floor most
  sessions never connected.
- **The expected slot** (`Receiver.expect`, `cpm.prime_lock`, `ReplySlot`). After my burst
  ends the engine tells the receiver where the peer's reply should start: the median of
  its last 8 starts past my burst's end (`ReplySlot`, `TOL_S` 0.15 either side; learned
  online, so PTT, sound card and decode latencies need only be stable), the CPM grids my
  session expects it in (`Session.expecting`: my latest burst's mode and the two I
  recommended), and the peer's CFO from its last burst. Once the audio holds every second
  header copy of a start in the window and nothing locked, `prime_lock` looks there once:
  every start at T/4, CFO +-R/16, any valid word, scored by `tone_llr` over every row the
  word fixes (front, mid block, both header copies, each floored at 0). `PRIME_LLR` 16:
  27000 windows of noise, OFDM bursts and the other grids' bursts scored at most 15.1
  (runs/primed-rx/plock_fa2.txt); bursts the blind paths lost read 20-60. A lock it makes is
  a header like any other (the session's wait extends to the burst's end).
- **Measured, code level** (`scripts/primed_study.py`, 200 bursts a point through the real
  receiver, PEP-referenced cell SNR; runs/primed-rx/ctl_code_level.txt,
  plock_code_level.txt). 10% failure point of an ACK's control, all bursts sent, blind ->
  primed with the cumulative ACK unknown -> and the expected slot too:
  - fsk16r25-r1/3: awgn -17.95 -> -20.15 -> -20.53, mpp -14.72 -> -17.22 -> -19.03,
    mpd -15.00 -> -16.83 -> -19.04, mpg -10.38 -> -14.43 -> -15.14.
  - fsk8r50-r1/3: awgn -15.38 -> -18.29 -> -18.61, mpp -12.19 -> -15.39 -> -16.53,
    mpd -12.37 -> -15.38 -> -16.84, mpg -7.75 -> -11.40 -> -11.80.
  - fsk32r62-r1/3: awgn -12.91 -> -15.43, mpp -8.74 -> -13.04, mpd -8.62 -> -13.58, mpg
    -7.42 -> -10.64 (its lock was never the limit).
  - Given the header, primed controls gain 2.5-3.2 dB on AWGN and 3.2-8.2 dB on fading
    (mpg's long fades most); the expected slot then takes the narrow grids to within
    0.0-0.9 dB of a known start and word. ACK modes: ack-1f and n4-ack-2f were control-limited and gain 2-3 dB; the
    4f/8f ACKs and the LDPC modes are header-limited (0.0-0.6 dB).
- **Measured, sessions** (loss studies, 48 paired seeds, DATA2G_PEP_REF_DB=5, shift+cpm,
  runs/primed-rx/loss5_paired.txt): the cell SNR where 10 bps is delivered moves -0.34 dB
  (SE 0.08) awgn, -0.96 (0.16) mpp, -0.84 (0.13) mpd, -0.84 (0.14) mpg; 40 bps -0.12 to
  -0.48. Floor cells +10-30% (mpp -13 +25.9% SE 5.6, mpd -13 +27.8% SE 4.4), mid cells
  unchanged (awgn -4, +10 identical; mpp 0 -0.2% SE 1.0, mpg 0 +0.7% SE 0.6). Forced
  fsk16r25-r1/3 (forced5_paired.txt): 5 bps reached 0.53 dB (SE 0.04) lower on AWGN,
  1.73 (0.13) mpp, 1.44 (0.12) mpd, 2.21 (0.19) mpg; at AWGN -19, where no session
  delivered, 21 of 48 now do. Chat (`chat_probe.py`, 24 seeds, chat5_paired.txt): mean
  latency of the messages both runs delivered -2.1 to -4.9 s on mpp -12..-10, mpd -11..-9,
  mpg -8 (SE 0.9-1.9), -0.5 to +0.5 s on AWGN (within SE); sessions lost to link loss 7
  and 9 of 72 at mpd -11, 2 and 3 at awgn -12 (chatm5_paired.txt): the three inspected ended on the
  ACK modes recommended for replies at mpd -9..-11, whose OFDM headers are not heard there.
- **False accepts.** Each primed decode is a 24-bit CRC check on at most 4 paths: 2^-22.
  A failed control's 6 tries are 24 checks, as many as its blind decode's (plain and two
  cuts, 8 paths each): its false-accept chance stays 24 x 2^-24 (2^-19.4). Measured
  (`scripts/primed_fa.py`, 200000 decodes a source and hypothesis, c16r25 controls): paths
  passing the CRC's low 8, 12, 16 bits at 0.57-1.4 x 4 x 2^-w on noise, on a real control
  that contradicts a pinned bit, and on my control under another session's key; no
  24-bit pass in 1.2 M. The score test drops 79-91% of the noise passes and 35-65% of the
  others on top. A primed lock on noise: 0 in 27000 windows at 16.
- **Adversarial tests** (tests/test_primed.py, Python and C++ alike): stations whose
  primed retries return forged controls (the hypothesis, random where it knew nothing) a
  third of the time never deliver a wrong byte and end delivered or in a bounded
  disconnect; forged connect frames mostly fail to unpack.
- **CPU** (x86, native): a primed control decode 0.12 ms (a blind CPM control decode with
  its cuts: 0.31); `prime_lock` per window 8 ms (c16r25, c8r50), 12 ms (c32r62); the Pi 4
  runs this DSP about 12x slower: about 0.1-0.15 s once per expected reply, under the
  receiver's 0.25 s search hop.
- **Not primed:** LDPC controls; OFDM acquisition and headers (the 4f/8f ACK modes are
  header-limited there); a reply that starts outside the window.
- The outcome model learned the old control failure rate (the ACK modes' and CPM's at the
  floor), and the shifter leaves a failing mode on control losses. So a control only a
  primed retry read is reported to the policy as the blind decode saw it (lost): with it
  reported as read, chat at awgn -12 stayed in OFDM ACK and polar modes whose data failed
  (mean latency +2.6 s, SE 1.2, 72 seeds) where the blind run had moved to CPM. Until the
  outcome data is regenerated with priming on and the model retrained, the shifter picks
  modes as before and the session gains above are without it.

## 3b. Nods (`CAP_NODS`, 2026-11)

At the floor a control-only reply costs a whole CPM burst (c16r25: 5.0 s) to say what its
listener mostly knows already. A nod says it without words: one of M keyed c16r25 tone
sequences, L = 64 tones (2.56 s), detected where the listener expects the reply, not
decoded. The native host's "Nods" setting (`--no-nods`; default on, from the next session:
`Engine::set_nods`) turns them off for a station, both directions: it clears `CAP_NODS` in
its `CONNECT`/`CONNECT_ACK` and does not listen, so its peer sends it none. For a link whose reply timing is too
unsteady for the slot (K2CR's TX playout lag on air, 2026-11-13). `DATA2G_NOD=0` turns them off
everywhere (Python too) for A/B runs.

- **Who nods to whom.** Negotiated at connect via `CAP_NODS` (bit 0 of `caps` in `CONNECT`
  and `CONNECT_ACK`, §7; replacing the pre-1.0 `T_NODS` TLV). A station sets `CAP_NODS` when
  it listens for nods (`Session.nods` and `link.NOD` both on), and sends nods only to a peer
  that advertised `CAP_NODS` (`Station.nod_peer`).
- **Family.** M = 32 sequences of L tones, splitmix64 seeded with (0x5167, session key,
  sender's direction, the nod's burst number mod 8, the peer burst it acts on mod 8),
  16 tones per output (Python `nod.family` and C++ `nod::family` agree, pinned in
  tests/test_nod.py): a nod matches only the one turn it answers. Which of the M
  carries the meaning; 20 are used, 12 reserved (a detection of one is no nod).
- **Codebook** (`nod.CODEBOOK`): a fresh control-only reply, ack {all, unchanged} x
  recommend step {0, +1, -1, +2, -2} x T_DUPCTL {absent, present}. Anchors: A is the
  peer burst I act on, R my burst A acted on. A reply nods only if R is my previous
  burst (so the peer knows which burst I answer). "all": cum is one past the highest new
  codeword A carried (A carried new data); "unchanged": cum is R's. The step is a flat
  offset `core.recommend - r_rec` in the session's table (§4; no band fence, so cross-band
  steps within ±2 nod directly). A control the codebook does not cover (a partial ACK, a
  recommendation jump past ±2, resends, any other TLV) goes in full.
- **Kept fields.** `size_hint`, `T_REPLY` and `T_CHAT` are not carried: the listener
  keeps the peer's last values, so a control nods only if they equal my previous
  burst's (all three are absolute: a nod leaving an old size hint in force shrank every
  data burst at awgn -18 to one codeword). `T_DUPCTL` is carried as an absolute bit.
- **Where.** Only as the session's direct reply (a held one too, §6a), in the peer's
  expected slot (§3a `ReplySlot.nod_window`: ±0.6 s about the last 8 gaps' median,
  0.25 s more on the late side after a burst that said `drained`); the listener searches
  there after each of its bursts. On air (2026-11-12, KC2G -> K2CR) one station's TX lag
  (its burst's end to its rig back on receive) varied 0.2-1.3 s, its peer's reply gaps
  1.35-2.22 s: 11 of 21 nods fell outside the median ±0.15 s and 6 or more were missed,
  though every one scored 89-176. 2026-11-15: the gaps' spread ±0.15 s (capped ±0.6 s)
  still missed 5 of 35, all early (nods start ~0.15 s sooner than full replies, and 8
  gaps undersample a ~1 s spread); ±0.6 s about the median caught all 35. The primed
  lock keeps ±0.15 s (a missed slot falls back to the blind lock, and its CPU grows with
  the width). A nod is
  never repeated on a timeout (its listener looks in its reply slot only): the master
  polls instead, in full.
- **Lost nods** (`Station._nod_fate`, #403). A nod's fate is settled on the peer's next
  decoded burst. Heard: it acts on the nod's burst. Lost: it acts on another of mine (a
  repeat, or a poll). The master also counts a skip in the callee's burst seq as heard:
  the callee only sends in answer, so a burst it sent that I never decoded answered the
  nod. The callee can't use a skip: the master's polls take new seqs unanswered. After a
  lost nod my next 2^(n-1) bursts go in full (n nods lost in a row, at most
  `NOD_HOLD_MAX` 8); a heard one resets n. Stats `nod_heard`, `nod_lost`.
- **What the listener learns.** A nod carries no receiver measurements: the engine has nothing
  to give `policy.observe`, and the session calls `policy.observe_nod` instead. The gear
  shifter's gap input keeps running from the last measured burst, as in its training rows.
  Measured replies come back by the probe (§8, `NOD_PROBE_AFTER`).
- **Why not polls.** A poll restates a burst its peer may not have heard, and then the
  peer cannot expand it (nor looks for it): at mpg -12, 35 of 66 poll nods went where
  the callee had missed that burst (each a further timeout), 30 were heard, 1 scored
  under THR; mpg -12 lost 5.3% with them (+2.1% without). Replies were all detected
  (305 of 305, 8 cells). Their 6 meanings were dropped from the codebook.
- **Detection** (`nod.detect`). The square-law tone metric over the window in T/4 steps
  at the slot's CFO, then the best 4 sequences rescored coherently
  (`cpm._coh_run_llr`). Accepted on either score, each with its runner-up under its
  threshold and a used meaning: the coherent score at least `nod.thr`, or the square
  law's at least `nod.sq_thr` (#400). None if the two accept different meanings.
  - Why both: on fast fading the coherent score fails for nods the square law ranks
    first. hilat-d 0 dB: 0.72 detected on the coherent score alone, 1.00 with both.
  - Thresholds: the exponential tail over the 90% point of 100,000 noise slots' best
    (±0.15 s, 8 starts; `runs/sig2`), each at 0.5e-6 false accepts per slot so the pair
    holds 1e-6. `THR` 38.44 (scale 2.08; 37.0 alone at 1e-6), `SQ_THR` 21.96 (scale 1.79).
    A wider window adds each scale per e-fold of starts: at ±0.6 s (31 starts) 41.26 and
    24.38. 20,000 noise slots at ±0.6 s fit 39.05 and 23.50 there, with no false accept.
  - `scripts/nod_accept_study.py` (200 paired trials a cell, ±0.6 s), 10% points,
    coherent alone -> either: awgn -19.1 -> -19.0, mpg -12.0 -> -11.8, mpp -15.8 ->
    -15.9, mpd -15.4 -> -16.0, hilat-m -14.2 -> -16.0, hilat-d -10.0 -> -12.4 dB (mean
    power in 2500 Hz). No wrong meaning in either arm.
  - Sessions (`loss_study`, PEP 5, shift+cpm, seeds 400-415 x 600 s, Python, paired
    against the coherent score alone; caller sends / callee sends `--callee-sends`):
    hilat-d -4 +5.8% / +13.9%, +4 +24.4% / +73.5%, +12 +29.9% / +84.3%. Nods heard on
    hilat-d +12: 82/248 -> 323/324 (callee sends 136/394 -> 329/329). awgn -16/-18,
    mpp -14/-16, mpg -12, mpd -13, hilat-m -8/0, lowlat-d -4/0: identical sessions, every
    nod decided the same.
- **CPU** (`data2g-bench-rx --nod 50`: one search of the ±0.15 s slot, after each of my
  bursts, on the session stage): x86 desktop 4 ms (C++), 6-13 ms (Python); Raspberry
  Pi 4 10.6-11 ms (17.6 ms with the governor still ramping), whether a nod is there or
  not. Under 0.3% of a core at one burst every 5 s; the receiver's own listening on the
  Pi is ~3.2 ms per 20 ms feed (docs/pi-bench-cpm.md). The full ±0.6 s window costs
  +9% (x86 C++ 4.28 -> 4.68 ms; `DATA2G_NOD_BENCH_W` sets the bench's half-width): the
  per-start search is small next to the bins and the coherent rescoring. The slot's
  audio is held until searched: ~0.18 MB (~0.25 MB at ±0.6 s).
- **Monitor.** A nod sent or heard shows as the control-only burst it stands for, its
  head marked `(nod N: meaning)` (`Monitor::sent`, `Monitor::nod_heard` via
  `Engine::set_on_nod`).
- **Received.** A detected nod is handed to the link as the control-only burst it
  stands for (`NodRx`, the control `Station.nod_payload` synthesizes), with no
  receiver measurements; its outcome goes to the policy with `usable` None.
- **Census** (`scripts/sig_census.py`, CPM control-only bursts at the floor): all-acked
  73% of replies in bulk, 86% in chat; polls 14-19% of control-only bursts; partial ACKs
  too diverse to enumerate; T_REPLY changes in 22-26%, T_DUPCTL in 19-22%.
- **Sessions** (loss_study, PEP 5, shift+cpm, 16 seeds x 600 s, paired against nods
  off; delivered bps): awgn -18 +8.0% (SE 0.5), awgn -16 +12.1% (1.6), mpd -15 +4.9%
  (5.4), mpd -13 +3.4% (2.5), mpg -12 +2.1% (6.6), mpg -10 +1.6% (1.0), mpp -16 +11.1%
  (3.8), mpp -14 +4.9% (2.3). 1184 nods, all detected: 39% of control-only CPM bursts
  (mpg 5-6%: its control-only bursts are mostly polls and OFDM ACKs; awgn -16 71%).
  With poll nods: mpg -12 -5.3% (7.8), 95 of 1360 nods missed, all polls. (Measured
  with poll nods possible and session version 6, before T_NODS; the reply rules are
  the same.)
- **Study** (`scripts/sig_study.py`, round 2): 10% failure points awgn -19.2, mpg -11.4,
  mpp -16.2, mpd -16.3 dB (mean power in 2500 Hz) against today's primed control-only
  reply at -14.7, -10.0, -11.7, -11.8, in 2.6 s of air instead of 5.0.

## 4. Core control word (32 bits)

| bits | field | notes |
|---|---|---|
| 2 | frame type | 0 ARQ burst, 1 session control (§7), 2 probe/sound, 3 reserved |
| 2 | C - 1 | control codewords in this burst (1-4) |
| 3 | burst seq | this station's burst counter, mod 8 |
| 3 | acted-on | the peer burst seq whose ACK this burst acts on |
| 7 | peer cumulative | the next peer seq this station expects; all below received |
| 1 | reply lost | the peer's last burst repeated one this station already had (§6), or its ACK holds my abandon back (§4) |
| 6 | K | resends in this burst |
| 6 | recommend | the submode the peer should use next: flat index in `modes.RECOMMEND_TABLE` (`0..52` on HF: `0..5` 500 Hz CPM floor, `6..8` 2300 Hz CPM, `9..19` `w` + low `w48` interleaved by threshold, `20..29` high `w48`, `30..39` `n10`, `40..44` `n4`, `45..52` polar & ACK-only; `0..47` on FM). In a session with `CAP_SINGLE` on both sides, the index in its cap's own table instead (below). Value `63` (`modes.REC_EXT`) is an escape: the mode number rides in `T_REC_EXT` (§5) |
| 2 | size hint | peer burst length: shrink / hold / grow / max |

**Mode numbers and the session's table.** A mode has one number everywhere else (`T_REPLY`, `T_REC_EXT`, a broadcast's
reports): its index in `RECOMMEND_TABLE`, or, by rate, `64..75` for the `sc24` modes and `76..85` for `sc5`, then `86..89` for the 256-point
modes of both
(`modes.SINGLE_IDS`). The 6 bits of
`recommend` are that number too, except where both ends advertised `CAP_SINGLE` and the session's cap has a table in
`modes.SINGLE_TABLES` (`rec_code`, `rec_number`). The table is settled by `CONNECT` and `CONNECT_ACK` and never changes
in a session, so there is no state to disagree about.

| Code (2400 Hz, `CAP_SINGLE`) | Mode numbers | |
|---|---|---|
| 0..8 | 0..8 | CPM, as without single carrier |
| 9..13 | 64..68 | `sc24-4-r1/12` to `sc24-4-r1/2` |
| 14..34 | 9..29 | `w` and `w48` |
| 35..41 | 69..75 | `sc24-8-r1/2` to `sc24-64-r5/6` |
| 42, 43 | 86, 87 | `sc24-256-r3/4`, `sc24-256-r5/6` |
| 44..57 | 30..43 | `n10`, `n4` to `n4-qpsk-r2/3` |
| 58..61 | 45..48 | polar, `ack-4f` |
| 62 | 50 | `n10-ack-4f` |

| Code (500 and 1200 Hz, `CAP_SINGLE`) | Mode numbers | |
|---|---|---|
| 0..5 | 0..5 | the 500 Hz CPM floor |
| 6..15 | 76..85 | `sc5-4-r1/5` to `sc5-64-r5/6` |
| 16, 17 | 88, 89 | `sc5-256-r3/4`, `sc5-256-r5/6` |
| 18..23 | 9, 10, 12, 14, 16, 18 | `w` (1200 Hz only) |
| 24..46 | 30..52 | `n10`, `n4`, polar, ACK-only |

- A session has one band of single-carrier modes, by its cap: `sc24` at 2400 Hz, `sc5` at 500 and 1200 (`modes.single_band`).
- Left out at 2400 Hz, so sent by `T_REC_EXT` if ever recommended for data: `n4-16qam-r1/3`, 200 Hz wide and never the best there,
  and `ack-1f`, `n4-ack-8f`, `n4-ack-2f`. Data went in an
  ACK-only mode in 3 of 255,028 simulated data bursts.
- The slow `sc24` modes sit beside CPM for the nods' steps of ±2 (§3b). Of 2219 consecutive recommendations made with a
  CPM reply mode (19 weak cells x 6 seeds x 600 s, `loss_study`, seeds 40000+), 97.7% are within a step; the best order
  a search found has 97.9%. At 500 Hz (18 cells, seeds 41500+) 99.0% of 1388 are, and 99.3% at best.

Where the rest comes from:

- **CPM modes (`data2g.cpm`) carry control in a short codeword:** polar k=176,
  a 20 B payload, one per burst (twice under `ARQ_DUP`: the CPM header can
  announce only that). When control doesn't fit 20 B, the sender drops, in
  order: resends, then the optional extensions (`T_BUFFER`, `T_CHAT`,
  `T_REPLY`, `T_DUPCTL`; none is state the two ends must agree on), then the
  bitmap, then new data. A CPM data burst carries at least one data codeword
  and at most 8.

- **Duplicated control (`ARQ_DUP`, frame type 3):**
  - Each control codeword goes twice: RV 0, then RV 1 in the next slot.
    Everything after the doubled control span is mapped as usual.
  - The burst's receiver asks for it with the empty `T_DUPCTL` = 14 extension,
    when its outcome model predicts P(burst usable) < 0.9 for the recommended
    data mode. The sender honours it on data bursts only, and where the size
    hint has no room for data after both copies, sends one data codeword anyway.
  - If slot 0 fails alone, the receiver combines slots 0 and 1 and decodes the
    pair. A pair combined on a burst that wasn't duplicated fails its masked
    CRC. One whose frame type isn't `ARQ_DUP` is discarded.
- **Redundancy versions are explicit:** a `rv` extension lists 2 bits per resend, in
  slot order, and is always present when K > 0. (Polar resends are identical and
  Chase-combined; their RV field is 0.)
  - **RV r (LDPC)** sends positions [r·n, (r+1)·n) of the mother code's circular
    buffer, wrapping (`codes.rv_positions`).
    - The mother code is the same base graph with all its extension rows
      (`QCLDPC.mother`), rate about 1/5. Its first n bits are the frozen
      codeword, so RV0 is unchanged on air.
    - RV1 onwards are fresh parity until the buffer runs out, then repeats.
    - The receiver adds soft bits into the buffer (`codes.combine`). It decodes
      the mother code cut to the extent received (`codes.decode_buffer`).
  - **Measured on the PHY** (scripts/ir_study.py, runs/ir_study.csv): two
    transmissions with IR move the 50% point 2-6 dB below one transmission's,
    more at higher code rates. Chase gets 1-3.5 dB less than IR at rate 1/2 and
    above. At rate 1/5, where RV1 is mostly repeats, they are the same.
- **Which RV a resend takes:** the number of bursts carrying the codeword that
  the peer is known to have decoded (it holds their soft bits). That is the
  burst a reply acts on, and any burst before it whose own reply was lost
  (the peer then acts on a poll) that the ACK vouches for: a seq it newly
  reports received that no other burst up to the acted-on one carried
  (`Station._decoded_bursts`). Until 2026-11-10 only the acted-on burst
  counted, so after a lost reply and a poll the resends went at RV 0 again.
  A burst the ACK says nothing new of stays uncounted: RV 0 decodes alone.
- **Slot-to-seq mapping:** it follows from the acted-on ACK's missing list (the K
  resends) and `next_seq` (the new codewords). Every slot is then checked by its
  seq-masked CRC (§2), so a wrong mapping costs a failed decode, never wrong data.
- **The resend list is computed from one snapshot only:** the missing seqs of the single
  reply the sender acted on, taken in ascending order. The sender doesn't merge older
  ACKs. The receiver keeps a snapshot (cumulative + received set) for each of its last
  8 burst seqs, and computes the same first K.
- **A failed control slot is decoded again leaning on its padding.** A control is a few
  bytes (median 12, at most 28 in linksim sessions; up to 269 with an inline codeword,
  §5a) zeroed to its codeword's payload (46-396 B in the LDPC modes). LDPC is systematic,
  so the slot's own soft bits show where the zeros start: S(j), the sum over the sent
  payload bits from byte j on of log 2 P(bit = 0), gains about log 2 a bit of padding
  and loses on content's 1s. softmax(S) is the start's distribution, each payload bit is
  padding with P = P(start <= its byte), and one more decode adds log (1 + P) / (1 - P)
  toward zero to its soft bit (`codes.pad_prior`, `codes.add_prior`), CRC-checked under
  the slot's mask as usual. Receiver only: nothing on air changes. An `ARQ_DUP` pair that
  fails combined gets the same in its IR buffer (`codes.add_prior_buffer`).
  `DATA2G_PIN_EST=0` (`phy.PIN_EST`) pins at fixed cuts instead, 16 then 32 B
  (`phy.PIN_CUTS`, `codes.pin`), for A/B runs.
  - Polar sends no info bits: known ones are frozen instead (`codes.decode_raw_pinned`), and
    a polar codeword's info bits enter its info set ordered by Gaussian-approximation synthetic-
    channel reliability (`codes.polar_order`, a wire format choice): the CRC sits on the most
    reliable channels, payload bytes follow in decreasing reliability, and any fill sits on the
    weakest. Freezing a control's zero tail at any byte count `K` therefore reduces the code to
    the exact GA-optimal shorter polar code for `8K + crc_bits` bits. Cuts 6, 8, 12, and 16 B
    (`phy.POLAR_PIN_CUTS`: CPM's control carries 5-16 B of its 20), counted along the control
    stream, so a control spanning two polar codewords has its second one pinned. End-to-end on
    CPM (`fsk16r25`, `fsk8r50`, `fsk8w50`, `fsk32r62`, 200 paired trials): 6-8 B blind controls
    gain 1.1-3.1 dB on fading (and 0.4-1.8 dB at 12 B), primed controls gain a further 0.2-1.2 dB,
    and full 20 B payloads are unchanged.
  - Measured at code level (`scripts/ctl_prior_study.py`, AWGN through each mode's
    constellation, a 12 B control): the 10% failure point moves 1.0-6.0 dB lower, 4.0 dB
    the median over the 36 LDPC modes. Least in n4/n10 r1/5 (22-23 B payloads, 1 dB),
    most at high rates (qpsk-r3/4 6.0, w48-64l-r3/4 5.5).
  - The estimate against pinning at the exact length (`ctl_prior_study.py --boundary`,
    controls of 12-264 B, 400 a point, AWGN and i.i.d. Rayleigh, 36 modes): 10% failure
    point 0.0 dB worse (median at every length), 0.6 at most; 1% point 0.0 median, 0.8 at
    most. The fixed cuts were as good up to 32 B and lost 1.2-3.5 dB median from 48 B
    on. One decode either way (the cuts averaged 1.13); no wrong codeword passed its CRC
    in 2.4 M retries. A hard cut at the most likely start (0.1 dB median, up to 2.4 at 1%)
    and a second, posterior-fed pass (0.2 dB better at most, 1.13 decodes) were measured
    and not taken. The start itself: exact 70-80% of the time, -1 byte 3-9%.
  - Polar can only take hard cuts, and its failed list's best path says nothing useful
    about where the zeros start (a cut there recovered a fifth at most of what the fixed cuts
    did), so polar keeps them. The CPM control loses to an exact cut only between them
    (13-14 B: about 0.3 dB) and past 16 B.
  - The outcome model and the link abstraction still assume the old control failure rate,
    so the gear shifter picks modes as before until they are retrained.
- **A failed control is kept for its repeat.** A burst's first control codeword that
  fails blind, pinned and primed is combined with the same codeword of the bursts before
  it whose control also failed, in the same mode (`RxBurst.decode_repeat`). A repeat
  after a timeout, the robust polls and a CONNECT's robust tries (one nonce, one compact
  codeword) and their CONNECT_ACKs are bit-identical, so their soft bits add.
  - The payload must pass its CRC and score 10 nats on this burst's own soft bits: the
    sum can decode to an earlier, different burst's codeword, and that is not this one's.
  - A link control read this way is treated as a primed one: checked against the
    station's state, and not scored as a usable burst.
  - Kept until a control decodes or the mode changes. Connect frames: until one decodes
    or 30 s pass (`REPEAT_GAP_S`).
  - Only codeword 0, and not DISC. `DATA2G_REPEAT=0` turns it off.
  - A compact CONNECT's four robust tries (fsk16r25-r1/2, 150 a cell), heard by try 4
    alone -> combined: AWGN -15 dB 0% -> 97%, -14 dB 33% -> 100%; MPP -14 dB 5% -> 61%,
    -12 dB 61% -> 98%; MPD -12 dB 50% -> 100%. No wrong frame in 1650 runs.
- **If any control codeword fails** (blind, pinned, and primed: §3a), **the burst is discarded** and not answered. Without
  the control word the receiver can't tell our burst from another station's, and
  guessing the mapping is a divergence risk. The sender times out and repeats.
- **Another station's burst is not the peer's loss.** A burst whose first codeword
  converges (LDPC: a whole codeword, so what was on air) under neither the session key
  nor a session frame's is someone else's: the engine drops it before the gear shifter
  sees its measurements or scores it as lost control (`Session.foreign`). CPM control
  (polar) never says it converged, and a control that only converges as a pair is not
  told apart: those are scored as before.
- **A malformed control is a failed one.** A control that passes its CRC but can't be
  read is dropped the same way, with a warning in the log naming the fault, before
  any state changes. Examples: `T_RV` shorter than K resends, an empty `T_NEW`,
  `T_ABANDON` under 2 bytes, K or C past the burst's codeword count, a truncated TLV.
  Session frames likewise: an unknown `T_SESS` subtype (`CONNECT` included, which rides only
  under `COMPACT_CONNECT`), shorter than their subtype's length, a CONNECT whose caller is
  empty or has a space in it (the host's `CONNECTED` line can't carry one), callsign codes past
  the alphabet, a CONNECT or CONNECT_ACK cap code above 2. CQ and ID frames (§7a) too: a `T_CQ`
  under 9 B, with a cap code above 2 or whose callsign is empty or has a space in it
  (the host's `CQFRAME call bw` line has no way to say either), a `T_ID` under 10 B,
  callsign codes past the alphabet. No new recovery: repeats, the
  watchdog and bounded failure (§10) handle it. Before 2026-10 these raised out of
  the receiver (16% of fuzzed link runs with corrupted control).
- **Repeats:** a timed-out sender's first retry is the identical burst, with the same
  burst seq. The receiver recognizes it by that burst seq. Slots below its cumulative
  are ignored as duplicates.
- **Mode changes abandon outstanding codewords.** A resend must use its original
  submode, and a burst has one submode. So when the sender changes mode with codewords
  outstanding, it sends `abandon A` (A = its first unacknowledged seq). These rules
  came from bugs the fuzz tests found:
  - **Fresh bursts only.** Only a burst built as the direct reply to a peer burst may
    abandon, change the data mode or resync. Its ACK is then the peer's current
    state, since a station's receive state only changes when it handles the other's
    bursts. After a timeout the peer may have delivered past the stale cumulative,
    and re-slicing from it would corrupt the stream.
  - **Not when answering a repeat.** A burst that repeats the peer burst this
    station last answered (a late copy, or a crossing timeout repeat) carries an
    ACK that may predate this station's last burst. Its answer may not abandon:
    if that would take an abandon (a mode change or a due resync), it is control
    only, and the abandon waits for the next reply.
  - **Not on an ACK that data of mine may have crossed.** The same holds for a peer
    burst that acts on one of my bursts older than the last with data in it. The peer
    may have built it (a poll) before that data arrived, and have delivered past its
    cumulative since. Abandoning there ended about 1% of mobile FM chat sessions with
    the next rule's failure (issue #591). A burst that was really lost looks the
    same, so a mode change after one waits a turn. The control-only burst says
    `reply lost`, so the caller answers it at once (§6).
  - **Pre-abandon ACKs stop at A.** While an abandon is pending, a reply acting on
    a burst from before it describes the old slicing. A cumulative past A means
    the peer delivered old codewords there (a late burst); the sender can't map
    them onto the new slicing, so it disconnects (FAILED) and doesn't guess.
  - **Persistent, with an epoch.** Every burst carries the abandon until the peer
    answers one that did, polls and repeats included. The epoch lets the receiver
    apply each abandon exactly once. A receiver that missed a one-off abandon joined
    old and new slicing.
  - **Checked.** On first sight of an epoch, A must equal the receiver's cumulative.
    Otherwise the receiver disconnects (FAILED) and doesn't guess.
  - **No resends until a reply to a post-abandon burst.**
  - **Effects on both sides:
    - The sender re-slices its byte stream from A's first byte into the new mode's
      codewords, reusing seq A onward.
    - The receiver drops everything it buffered at or above A, and the stored soft
      bits for those seqs.
    - Nothing already delivered is ever affected.

## 5. Extensions (TLV, in control codewords or spare control bytes)

TLV type `0` begins zero padding. Types `1..127` are **ignorable**: a receiver that does not recognize the type skips its `len` bytes. Types `128..255` (`TLV_CRITICAL`) are **critical**: an unknown critical type makes the control malformed and drops the burst (§4).

| type | contents | when |
|---|---|---|
| new (1) | start seq (7 bits) of this burst's new codewords | any new codewords |
| abandon (2) | seq A (7 bits) and abandon epoch (8 bits) | mode change, resync |
| rv (3) | 2 bits per resend, slot order | K > 0 |
| bitmap (4) | 64-bit received map above the cumulative point | any gap |
| report (6) | SNR (0.5 dB), Doppler class, delay class, effective MI per constellation (4 x 4 bits) | every burst after a change, else every 4th turn |
| survey (7) | noise excess per band above the passband median (4 bits each), and busy flag | when it changes |
| sound (8) | "send your next burst in band B" (for the ACK-sounding up-shift, plan 5b) | shifter asks |
| buffer (9) | bytes queued (log2), so the peer knows whether to expect data | when it changes |
| reply (11) | 6-bit mode code (1 B), or empty (0 B) to clear back to none | when the reply recommendation changes (§8a) |
| chat (12) | empty: low-latency objective (§9) | when chat is on |
| cq (13) | packed callsign (8 B) and bandwidth cap code (1 B) | CQ frame, mask 0 (§9) |
| dupctl (14) | empty: ask peer to send data-burst control twice (`ARQ_DUP`) | when recommended data mode is marginal |
| comp (15) | 1 bit per data slot (resends, then new), MSB first, cut after the last set byte: the codeword is deflated (§9a) | a compressed new codeword, or a compressed resend the peer may not know is one |
| id (16) | packed callsign, session key: an ID frame, mask 0 (§7a) | periodically and after a session |
| drained (17) | empty: this burst's new codewords end the sender's queued data (a hint, §6a reply hold) | the burst that slices the last queued byte, only if it fits the control's padding |
| inline (18) | seq (7 bits) and comp flag, a data codeword's payload with trailing zeros cut, its 2-byte check (§5a) | the burst's last new codeword, when it fits the control's padding |
| ping (21) | FM sounding ping / reply body | FM ping burst, mask 0 |
| rec_ext (22) | the recommended mode's number (1 or 2 B, big-endian; §4) | when `Core.recommend == 63` (`modes.REC_EXT`); unknown numbers ignored |
| caps (23) | reserved for extended capability bitmaps when `CAP_EXT` (bit 15 of `caps`) is set | future |
| id_side (24) | with `id`: the sender's side (1 B: 0 caller, 1 called), then the other station's packed callsign (8 B) if it fits (§7a) | every ID frame since 1.1 |
| place (25) | FM (`arq/place.py`, [fm-adaptive.md](fm-adaptive.md)), 2 B, most significant bit first: the band wanted for the peer's data (6 bits, 63 none), 40 ms symbols (1), tilt (2), back-off (3), send a sounding (1), your bursts' starts are cut (1), I have your sounding (1), 1 spare | until the peer has acted on a burst that carried it, and when it changes |
| sounding (26) | empty: a sounding probe (`arq/probe.py`) follows this burst on the same PTT. Its receiver measures it before it answers | a station with enough queued, once a session, or when asked |

Types 5 (`T_RESYNC`), 19 (`T_NODS`), and 20 (`T_KEEP`) were retired before 1.0 and remain unallocated.

## 5a. Inline codewords (session version 4)

A short write costs a whole data codeword even though the control codeword in front of
it is mostly zero padding: 64 B in w48-qpsk-r1/2 is 1.78 s on air against 1.21 s for
control alone, and on CPM a data codeword is 3-10 s (fsk16r25: 14.58 s with one, 4.98
without). So the last codeword of a write rides in the control's padding when it fits.

- **Wire:** `T_INLINE` = 18. Its value is one byte, seq mod 128 | comp << 7, then the
  codeword's payload with its trailing zeros cut, then a 2-byte check. The receiver pads the
  payload back to the data mode's size (`payload_bytes`), so the codeword is exactly the
  one a data slot would have carried: 5 B on top of the payload.
- **The check** is the low 16 bits of CRC-32 over the codeword's identity
  (`burst.data_mask`: key, direction, compression, abandon epoch, seq) and its padded
  payload (`frames.inline_check`). It does for the inline codeword what the masked CRC
  does for a slot (§2). A late burst from an older slicing, or a control that passed
  its CRC corrupted (a 2^-16 false accept), fails it, and the codeword is ignored as a
  failed slot would be.
- **Accounting is a data codeword's.** It has its own seq, the burst's last new one
  (`T_NEW` starts the slots before it), and is ACKed, held, delivered, abandoned and
  re-sliced by seq like any other. Nothing in §3's slot mapping changes: a burst whose
  only new codeword is inline is a control-only burst on air.
- **Resends go in a slot.** The inline codeword arrives exactly when the control does,
  so it is missing only when the whole burst was lost. The master's identical repeat
  carries it inline again. After that, the acted-on ACK lists it missing and it is
  resent as an ordinary data slot. Its RV is 0: the receiver holds no soft bits for
  it, so a send inside a decoded burst doesn't count towards its RV (`Codeword.inlined`).
- **What is inlined:** only the last new codeword, and only when it ends the queued data
  (the tail of a write) and fits the control's padding after everything else. Optional
  hints and requests (`T_BUFFER`, `T_CHAT`, `T_REPLY`, `T_DUPCTL`) are shed for it, as
  they are for resends: on CPM's 20 B control, a 2-10 B line then saves a whole data
  codeword. `T_DRAINED` goes in after it, if it still fits. At most 252 B, a TLV's
  255 less the header and check. A bulk burst's last codeword is full, so bulk is
  unchanged until the stream's last burst.
- **Why only the tail:** filling every control with the next stream bytes saves a
  codeword only where the tail would spill into one more, which is the same condition
  (for a raw stream, `len mod payload` in 1..spare). And every inline byte gives up
  pinning (below) for the whole burst.
- **The cost is control robustness on those bursts, much reduced by the padding
  estimate.** A control that fails plain is decoded again leaning on its padding (§3),
  wherever it starts. With fixed cuts at 16 and 32 B an inline codeword that pushed the
  control past 32 B left nothing to pin, and the control failed where a data codeword
  does, taking the burst's ACK with it (and IR combining for that codeword: a lost
  inline codeword is resent fresh). The estimate keeps the gain at every length, less
  the padding the inline bytes take.
  - Code level (`ctl_prior_study.py --content N`, the 36 LDPC modes, 10% failure
    point with pinning): a 24 B control (12 B plus a short inline codeword) is 0.5 dB
    (median; -1.5 to +2.5) worse than a 12 B one. At 48 B the pinning gain is gone: 4.0
    dB median (up to 6.0), and the control fails where data does. Pinning past the
    exact length wins back 3.0 dB median there, and the estimate (§3) gets within 0.0
    dB median of that in one decode: 2.4-3.5 dB over the fixed cuts at 48-96 B, 1.2-2.3
    at 128-264 (AWGN, Rayleigh).
  - Sessions, 2026-10-27 (paired, DATA2G_PEP_REF_DB=5, native, `chat_probe.py`, first
    message excluded; mean latency change, SE): chat 50-200 B (48 seeds) awgn 10
    -0.51 s (0.02), mpp 5 -0.32 (0.10), mpp 0 -0.93 (0.16), awgn 0 -1.01 (0.08),
    awgn -6 -0.56 (0.06), mpp -6 -1.05 (0.27), awgn -12 and mpp -10 within noise
    (SE 1.6-1.8). Chat 2-10 B lines: -0.57 s at awgn 10, -1.1 at awgn 0, -3.0 at awgn
    -6, -3.3 at mpp -6, -5.6 at awgn -12, -5.8 at mpp -10 (medians 5.8 to 2.8 s at -6
    dB, 10.3 to 4.8 s at -12: CPM sends the line with no data codeword). Shedding the
    hints doubled the CPM gain. Winlink sessions (48 seeds) 5.0% shorter at awgn 10
    (SE 0.3), 1.5% at awgn 0 (0.5), within noise on mpp and mpg. Bulk (`loss_study`,
    16 seeds, 9 cells incl. awgn -10 and mpp -8): bit-identical, its tail is never
    reached in the horizon. Inlining only when no data slot is left took most of the
    chat gain away (awgn 0: -0.03 s against -0.89).
- **Off switch:** `DATA2G_INLINE=0` (`link.INLINE`) never sends one, for A/B runs. A
  station always receives them. A version 3 peer ignores the TLV, and each inline
  codeword then waits for its resend in a slot.

## 6. Turn rules and timers

- **ACK:** every burst acknowledges the peer's last burst through its control word. There
  are no separate ACK frames.
- **Turn time:** the station holding the turn answers within `T_turn` of the peer's
  burst end. That covers decode, PTT and audio, target 1.0 s, configurable per station
  and exchanged at connect.
- **ISS timeout:** peer burst end + `T_turn` + the airtime of the longest reply the peer
  could send in the recommended mode + 1 s.
- **On timeout** (plan 5a), step by step:
  1. **Repeat:** resend the same burst, with the repeat bit set, the same RVs and the
     same burst seq. The IRS re-sends its last reply, with its own repeat bit set.
  2. **Shrink:** fewer codewords, one step more robust, and recommend a more robust
     reply mode.
  3. **Robust floor:** the most robust polar mode in the narrowest band both allow.
  4. **Probe:** after 6 misses, one robust probe every 10 s. Link lost at 90 s:
     disconnect and report to the host.
- **Who retries:** only the caller (the session's master) retries on timeout. The
  callee only ever answers, carrying its own data in its replies. It starts a turn
  itself only from idle. Otherwise, after a lost reply, both would be waiting and both
  would key.
- **Polls:** past the first identical repeat, the master sends control-only bursts
  (frame type PROBE), with no data and no abandon, in the escalated mode. The reply
  to a poll restores an exact ACK.
- **Lost replies escalate the replier.** A repeat or a poll tells the callee its last
  reply was lost, and it makes its next reply more robust.
- **Lost reply vs lost data:** the core's repeat bit, set in a reply, means "your last
  burst repeated one I had already received, so my previous reply was lost". The sender
  then makes the recommended reply mode more robust, and doesn't down-shift its own
  data. Repeats themselves are recognized by burst seq, not by this bit.
- **Idle:** when both buffers are empty, the station that just received an empty burst
  stays silent. Either may start the next turn when data arrives, after
  listen-before-talk plus a random 0-2 s backoff. A keepalive probe is sent every 60 s
  of silence, and the session closes after 300 s.
- **Listen before talk** applies only to turns that don't follow a peer burst: idle
  starts, connects, probes. The shifter's own turns keep the protocol's timing.

## 6a. v1 implementation choices (data2g/arq/session.py)

- **Idle:** the caller keeps the link alive with a poll a random 15-30 s after the
  last exchange.
  - The callee breaks idle itself when its host writes: a wake burst, built like any
    other (data, its ACK), once the caller's t_turn + 2.5 s + 1 s plus a random 0-1 s has passed
    in silence since its last burst. By then the caller's answer or timeout retry
    would have started. A header heard meanwhile holds the wake past that burst.
  - Only from idle: the callee's last burst carried no data, so the caller's receive
    state is exactly what the callee last heard it ACK, and the wake may be a fresh
    build (abandon, re-slice, mode change).
  - The callee owns no retry timer. An unanswered wake is repeated identically (to
    the caller, a repeat: its reply was lost) after the same guard plus a random
    backoff that doubles with each send (0-1, 0-2, 0-4 s, ...: CSMA-like). At most 2
    sends per idle period, 6 with chat on. After that the caller's keepalive
    collects the data. Any burst from the caller cancels a wake.
  - Reply hold: when a burst brings the callee's host data and its delivery reaches
    where the caller said its queued data ended (the new data end of its last burst
    with `drained`, `Station.peer_drained`), and the callee has nothing to send, the
    callee holds its reply 250 ms (REPLY_HOLD_S). The burst that completes it may be a
    resend, which says no `drained`; a `drained` burst that lost codewords is not
    held for. An interactive host's answer
    (a BBS prompt) then rides the reply instead of waiting for a wake. A host write
    ends the hold (or starts the 100 ms coalesce, CHAT OFF). The reply stays a fresh
    build: the callee's receive state changes only on the caller's next burst. Bulk
    bursts don't carry `drained`, so they are answered at once. linksim winlink
    (40 paired seeds): sessions 11% shorter on awgn 10 and mpp 10, 4% on mpg 5; 0.5 s
    gained nothing over 0.25 s.
  - The caller holds its reply the same way: otherwise its host's answer waits for
    the callee's control-only reply and another turn (in B2F, every proposal). Neither
    station holds in a recovery (`reply lost`, an abandon, `recovering`). chat_probe
    winlink, shift+cpm, 16 paired seeds (0-15), 900 s, PEP 5, against cc9c841: the
    caller's answers to the callee's messages came 1.8 s sooner (median) on awgn 10,
    -4 and mpp 0, 2.0 s on awgn -10, 2.6 s on mpp -3 and mpd -3. Every message, per-seed
    mean +- SE: awgn 10 +0.03 +-0.18 s (6 seeds better, 10 worse), awgn -4 -0.73 +-0.15
    (16/0), awgn -10 +2.83 +-0.94 (4/11), mpp 0 +0.05 +-0.62 (9/7), mpp -3 -0.33 +-1.27
    (7/9), mpd -3 -2.30 +-0.65 (13/3; sessions done 15.7 +-4.1 s sooner, 11/1). Waiting
    for the drained end (above) was worth 0.2-1.4 s a message on awgn 10 and the fading
    cells. What still costs: data that rides a held reply goes without the control-only
    exchange that came first, and the shifter then settles on other modes (awgn -10:
    the callee acks a long transfer in 2.6 s CPM nods instead of 1.1 s n10-ack-4f;
    awgn 10: the data goes in a rate that loses codewords).
  - While a reply is held (`Session._hold`) the air is not free (`idle()`: no
    broadcast burst goes ahead of it), a host write brings it forward but never later
    than the hold's end, and another burst heard leaves the hold standing. With no
    write it goes as a direct reply would: a nod where it can.
  - After a burst that carried data toward its own drained end (`Station.sent_drained`,
    while connected), its sender looks 250 ms further for the reply (`ReplySlot.late`: the expected slot,
    §3a, and the nod search, §3b), and learns a start nearer the median plus 250 ms
    than the median less those 250 ms.
  - Otherwise the caller answers a burst that arrives while its idle poll waits at
    once, data or not. It stays the only station that retries on a timeout, except for DISC.
  - The caller also answers at once a burst carrying `reply lost` or an abandon. The
    callee holds data either way, and an escalated answer can be control only: idling
    would leave it to a wake about 5 s later.
  - DISCONNECT breaks idle the same way: the caller sends DISC in place of its
    waiting poll, the callee as a wake. A station with unacked data sends it first.
    The callee's DISC wake waits the 1 s guard alone, not the whole wake wait, when
    the caller said its data ended (`Station.peer_drained`) and nothing is in
    recovery: the caller has nothing to answer and idles to its keepalive. LinBPQ
    sends ABORT 3 s after DISCONNECT, which the ~5 s wake missed (#439). Only a lost
    reply has the caller retry meanwhile, and a collision then costs a DISC try.
    A DISCONNECT while the caller's poll is out (its reply timer running) turns
    that timer's expiry into the first DISC try, not another poll (#439).
    Either side retries its DISC on a timeout (DISC_TRIES).
  - DISCONNECT while dialing ends the dial. A CONNECT on air has its reply window
    run; a callee that answers gets the DISC next, else the session ends with no
    more tries. A CONNECT not yet on air is dropped. DISCONNECTED is `CLIENT
    unconfirmed`. BPQ32 sends ABORT 30 s after an unanswered DISCONNECT, and five
    tries take about a minute (#215).
  - ABORT closes at once and sends nothing, but the engine keeps the aborted
    session's link for LINK_LOST_S (`Engine._aborted`). While no other session is
    under way, a DISC from its peer under its key still gets a DISC_ACK, with the
    station's ID after it (`Session.answer_disc`). The peer, which never heard of
    the abort, then closes in one exchange instead of trying out its DISCs (#439:
    LinBPQ's ABORT 3 s after DISCONNECT, the caller's DISCs heard and unanswered).
  - v1 (until 2026-10) let only the caller start turns, polling 2 s after the last
    exchange and doubling to 16 s (2-4 s with chat on): up to 16 s of callee latency,
    and constant keying.
- **Turnaround (t_turn):** each station's own, from the end of the burst it hears to
  its reply keyed (decode, DD, PTT), advertised in its CONNECT or CONNECT_ACK. Its
  decode keeps to it (DD stops at that deadline); the other side's reply timers allow
  it. Before the handshake completes, a station assumes its own.
- **Waiting for a reply:** the peer's t_turn + 1 s for the reply to start, detected as a decoded
  burst header. The header gives submode and codeword count, so the wait then extends
  to the reply's known end. The master doesn't sit through a worst-case reply length
  before retrying.
- **DISC reply timer:** DISC_ACK uses the received DISC's mode and control-codeword count, so before a retry the disconnecting station adds that reply airtime to its reply-start window. This keeps a retry from starting over an ACK whose header was missed, including a slow FSK ACK. After the last try it does not wait: a missed header leaves nothing to decode. A retry goes only if its own reply window ends within `DISC_BUDGET_S` (29 s) of the first try, since BPQ32 sends ABORT 30 s after an unanswered DISCONNECT; otherwise the session closes `unconfirmed` at once. At t_turn 1 s, the default ladder (the cap's connect mode, then ROBUST_CONNECT) keeps its three tries (28.7 s unanswered); a DISC whose every try is in ROBUST_CONNECT gets two. A heard ACK still closes the session immediately.
- **Link lost:** 90 s after the last decodable burst from the peer, on either side:
  60 s of retries past the keepalive's longest gap (30 s).
  The link core's consecutive-timeout count (12) applies only in the lockstep tests,
  which have no clock. In a session it tripped on links that were slow but alive.
- **Listen before talk** before any turn that isn't a reply (retries, polls): a
  station doesn't key over a carrier whose header it failed to decode.
- **Connect frames need a mode with >= 20 B payloads,** so the unified 20-byte `CONNECT`
  fits one control codeword on every connect mode (OFDM and CPM alike, including FM's 23 B
  `n10-qpsk-r1/5`). At 20% codeword loss, a 2-codeword CONNECT and CONNECT_ACK round
  trip got through only ~29% of the time.
- **A closed callee keeps its session key,** and answers a repeated DISC with
  DISC_ACK, since its first DISC_ACK may have been lost.

## 7. Session control frames (type 1)

Session protocol version is `1` (`MIN_VERSION = 1`, `MAX_VERSION = 1`).
`CONNECT` is sent as a single 20-byte codeword under `burst.COMPACT_CONNECT` (`ctl_mask(0, 4)`,
no `Core` or `T_SESS` wrapper) in the most robust mode the bandwidth cap allows (both OFDM and CPM).
Its two callsigns are base-40 packed into 54 bits each (up to 10 characters from the 40-character
alphabet `A-Z 0-9 / -` and space, right-padded with space; `40^10 < 2^54`).
Other session frames (`CONNECT_ACK`, `CONNECT_NAK`, `DISC`, `DISC_ACK`) ride in `T_SESS` inside a
type-1 control codeword; CQ, ID and ping frames keep 6-bit callsign packing (8 B).

| frame | contents |
|---|---|
| CONNECT (20 B) | version (4 bits), caller (54 bits, base-40), callee (54 bits, base-40), nonce (16 bits), bandwidth cap (2 bits), `T_turn` (6 bits, tenths of a second), `caps` (16 bits, optional capabilities: bit 0 `CAP_NODS`, bit 1 `CAP_NOFRONT`, bit 2 `CAP_SINGLE`, bit 15 `CAP_EXT`), `req` (8 bits, mandatory peer constraints: bit 0 `REQ_TX_CONST_ENV`) |
| CONNECT_ACK (8 B) | subtype, nonce echo (2 B), accepted cap (1 B, minimum of both), `T_turn` (1 B), `caps` (2 B), `req` (1 B) |
| CONNECT_NAK (5 B) | subtype, nonce echo (2 B), reason (1 B: 1 version, 2 not listening, 3 busy, 4 refused by the host, 5 caps), detail (1 B: `(MIN_VERSION << 4) | MAX_VERSION` for reason 1, unsupported `req` bitmask for reason 5, 0 otherwise) |
| DISC / DISC_ACK (1 B) | graceful close; DISC is retried 3 times |

Capability negotiation: unknown bits in `caps` are ignored; an unknown bit in `req` (`req & ~SUPPORTED_REQ`)
is rejected immediately by the callee with `CONNECT_NAK` reason 5 (`NAK_CAPS`, detail = unsupported mask),
and a caller that receives an unsupported `req` in `CONNECT_ACK` closes immediately (`refused: CAPS 0x<hex>`).
A `CONNECT_ACK` or `CONNECT_NAK` goes in the mode its `CONNECT` came in, unless that is wider than the callee's
own bandwidth cap: then in the callee's connect mode. So a 500 Hz station called at 2400 Hz never sends a wide burst.
A callee whose `[MIN_VERSION, MAX_VERSION]` excludes the caller's version replies with `CONNECT_NAK` reason 1
(`NAK_VERSION`, detail = `(MIN_VERSION << 4) | MAX_VERSION`).

`REQ_TX_CONST_ENV` (bit 0 of `req`, HF only; issue #211): set by a station whose transmitter only supports
constant-envelope waveforms (e.g. a QDX or QMX in DIGI mode; `--tx-const-env`, `Engine.set_tx_const_env`).
That station transmits only CPM/FSK modes (including `CONNECT`, cross-mode `CONNECT_ACK`/`CONNECT_NAK`,
`DISC`/`DISC_ACK`, CQ and ID frames), while still receiving OFDM normally. Its peer constrains its gear-shifter
recommendations (`policy.peer_const_env`) to CPM/FSK modes for that direction while continuing to send OFDM
in the other direction. On FM (which has no CPM modes), `SUPPORTED_REQ` excludes `REQ_TX_CONST_ENV`.

`CAP_SINGLE` says a station takes the single-carrier modes and reads `recommend` by the session's
own table (§4). It is
advertised only by a station that has them on (`Session.single`: the host's "Single-carrier modes",
`--single-carrier`, `Engine.set_single`; on by default). A session uses them, as data
modes, only if both ends advertised it. No version changes: an old station ignores the bit and is never sent such a
burst, and one that overhears it finds an unknown front.

CONNECT retries: 6 tries, 3-5 s apart with jitter, then fail to the host.
A CONNECT_NAK ends them at once: the caller closes with `refused: <reason>`.

A session whose connect frame came in the retries' mode was not answered in the cap's
connect mode. If the path is why, it starts at the top of the escalation floor (§6):
control-only bursts go in the robust mode from the first turn, the caller's first burst
is one of them, and the floor decays as any does. The caller decides, from its reading
of the CONNECT_ACK (`policy.weak_path`): `snr_est` under −6 dB or `spread_est` at least
6 Hz. A first CONNECT lost to QRM, or to a callee that was scanning, leaves a good
reading, and the session starts at the bottom like one made by the first try. The callee
does not decide: it takes the floor when the caller's first burst arrives in a robust
mode. Nothing on the wire says so (`Session._robust_start`).

A caller that starts there has one reading of the path, the CONNECT_ACK's. Until a data
burst of the callee's is usable, the data mode it asks for stays within 2 dB of that
reading (`ROBUST_START_DATA_MARGIN_DB` over the mode's steady-channel threshold; none
that robust: the most robust there is), and it asks for the burst's control twice.

A CONNECT addressed to a station is decoded in every state, so it is always
answered: CONNECT_ACK while listening, CONNECT_NAK otherwise. The NAK is not the
session's burst: it starts no reply timer or wake. A station with its own burst
queued sends that instead, and refuses the caller's next try.

## 7a. ID frames

Station identification, readable by anyone listening (data2g/arq/engine.py).

- **Frame:** a control-only burst, frame type SESSION, mask 0, in the cap's connect mode, as a
  CQ frame is. It carries a `T_ID` = 16 extension: the packed callsign (8 B), then the
  16-bit session key it identifies for (2 B). One codeword in every connect mode.
- **Its side (1.1):** `T_ID_SIDE` = 24 goes with it: 0 from the session's caller, 1 from the
  station it called (the direction in the session's masks), then the other station's packed
  callsign. Where that would take a second codeword (`fsk16r25-r1/2`: constant-envelope transmit)
  the callsign is left out. It is for whoever listens: a monitor that missed the CONNECT can name
  both stations' bursts from one ID. No station acts on it, and 1.0 skips it (an ignorable type).
  A body that isn't 1 or 9 B, or names another side, is passed over, and the ID stands.
- **Mask 0, not the session key:** under the session key anyone could still read it
  (§2), but only a station with the key could check its CRC. At mask 0, anyone can.
- **Outside the protocol:** no seq, no burst seq, never seen by the session. A receiver
  notifies it as `ID call key`, and logs it.
- **During a session:** at least every `ID_INTERVAL_S` (600 s, FCC 97.119), the ID goes
  back to back ahead of the station's own turn, on the same PTT.
  - A waiting caller that hears a one-codeword burst in the connect mode allows
    `REPLY_START_S` more for the reply's header. The reply follows the ID at once, and
    finding its header takes up to ~0.85 s, close to `T_turn`.
- **After a session:** one more ID, still with the expired session's key.
  - The station that closes on a DISC sends it right after its DISC_ACK.
  - Otherwise it goes `ID_GUARD_S` (2.5 s) after the close, and at least that long past
    the last burst or CW ID heard: the peer's ID frame then CW ID (`add`) outlast the guard,
    and CwSense takes ~1 s to hear the CW.
  - Nothing new goes out in that guard (KISS, CQ, a new session), so the peer's
    trailing ID is heard and not keyed over. A KISS frame queued during a session was
    lost that way.
  - **It goes before anything new:** while a station owes this ID, it sends nothing else
    (KISS, CQ, or a new session's CONNECT, CONNECT_ACK or CONNECT_NAK), so the ID ends
    the old session's transmissions and never lands in the new session (#438).
    - An answer due brings the ID forward, guard or not: the caller has stopped sending.
      The ID then delays the answer as one ahead of a turn does. (A DISC_ACK is the old
      session's: its ID follows it.)
    - A CONNECT of its own waits for the ID at its usual time; on a channel that stays
      busy, at most `ID_WAIT_S` (20 s) past the guard, then the first gap.
  - **The DISC_ACK's sender holds its own next call**, CQ and KISS (not an answer) for the
    peer's ID, which the peer would be deaf under: until `PEER_ID_HOLD_S` (5 s: the
    guard, and `REPLY_START_S` to hear its header) past its own ID, or once it hears the
    peer's ID frame, `PEER_ID_TAIL_S` (2.5 s) past that, when a CW ID following it would
    be heard, and as long past the CW ID.

## 7b. CW ID (session version 5)

A Morse ID in addition to the ID frames, or in their place (data2g/cwid.py,
data2g/arq/engine.py). Off by default.

- **Setting:** `Engine.cw_id`: `off` (ID frames only, as before), `add` (a CW ID
  with each ID frame), `only` (a CW ID in place of each). Speed `cw_wpm`, 15-40,
  default 20. data2g-host and data2g-gui: `--cw-id {off,add,only}`,
  `--cw-wpm WPM`, Settings > Station > CW ID; a client with DATA2G ON:
  `CWID OFF|ON|ONLY [wpm]`. A plain VARA client's `CWID ON|OFF` is accepted and
  ignored: the operator's setting stands.
- **Text:** `DE` and the station's call less any SSID (`DE W1AW`); about 4-5 s
  at 20 wpm for a 4-6 character call.
- **Tone:** 1500 Hz (config.FCENTER), inside every band and CPM grid (n4's
  1450-1600 Hz is the narrowest), so it passes any session's TX and RX filters.
  Constant envelope at the bursts' peak (1.0, engine._start_tx). Each key edge
  a 5 ms raised cosine: no clicks, under -40 dB of the tone 250 Hz off.
- **When:** where the ID frames go (§7a), and outside sessions:
  - ahead of the station's own turn every `ID_INTERVAL_S`, on the same PTT:
    CW ID, then ID frame (`add`), then the turn's burst;
  - after a session: after the DISC_ACK (ID frame, then CW ID), or
    `ID_GUARD_S` after the close;
  - outside a session (KISS, CQ frames, a refused or unanswered call): a
    transmission no CW ID covers plans one `CW_PLAN_S` (9 min) after it, or
    after the last CW ID when that came under `CW_GAP_S` (5 min) before it,
    so these never come closer than 9 min. It goes at the next chance: ahead
    of the next burst, or alone with the session idle, held by BUSY until
    `CW_FORCE_S` (10 min) past the plan's start, then sent regardless.
- **Hearing one (CwSense, every station, whatever its own setting):** per 20 ms,
  25 Hz bins 1200-1800 Hz (Hann) against a tracked noise floor. A window is a
  hit (one tone within +-50 Hz of 1500 over 10 dB above the floor, nothing
  100 Hz or more from it), quiet, or elsewhere (a burst: OFDM fills the
  bins, n4's other carriers, a CPM tone off the centre). Active when the last
  50 windows (1 s) hold 12 hits on one tone, 4 quiet ones and at most 6
  elsewhere. Receive audio may be muted for a while after the station's own
  transmission: 10 windows in a row 30 dB over the floor start the floor and
  the 1 s over, and a window of zeros leaves the floor alone.
  While active:
  - a waiting caller's reply deadline is at least `REPLY_START_S` away
    (`Session.on_cw`), as an ID frame's is: the turn follows the ID at once;
  - a callee's wake counts its silence from it;
  - nothing new starts (the session's poll waits, as for a burst arriving),
    and nothing outside a session (KISS, a CQ frame, a pending last ID) goes
    before `ID_GUARD_S` past it;
  - the host reports BUSY ON.
- **False locks:** a dash reads as a preamble (one carrier's tone for its 8
  repeats), and 1 in 64 such headers pass their CRC; the frame-pilot search
  finds w header copies in one too. A suspect OFDM lock
  (`Receiver.SUSPECT_SCORE`) that started before CwSense's third-latest hit
  while active is dropped (`Receiver.drop`), and the search goes on past it.
  A clear header is never dropped: CwSense reads n4 near its floor as CW now
  and then.
- **Unconfirmed suspect locks:** a suspect OFDM lock (score under
  `SUSPECT_SCORE`, or a header copy under `COPY_COMMIT_SCORE`) whose frame
  pilots have measurably not been there for `Receiver.RELEASE_S` in a row
  (3 s of pilot checks) is reported lost and let go; the search goes on past
  it. Before, it held this station's replies for the whole length its header
  claimed. In a row, not "never there": a false lock on another burst's data
  sees that burst's pilots on its own frame grid until the data ends.
  scripts/false_lock_study.py (2026-11-10), every arm on the same audio,
  RELEASE_S 0 / 1 / 2 / 3 s:
  - Seconds busy with nothing on air, 120 sources each: data whose preamble
    was missed 152 / 14 / 29 / 46; CW IDs 80 / 7 / 13 / 19; Hand-like tones
    near 1500 Hz 65 / 4 / 9 / 15.
  - 6336 real bursts (every OFDM submode, AWGN/MPP/MPD/MPG, -12..+4 dB),
    true bursts received 4551 / 4230 / 4390 / 4482; of those lost, the ones
    that decode any codeword offline: 26 / 12 / 5 (3 s: ACKs at -10 to -12
    dB). 3 s keeps the floor.
  - Frame pilots are there only when they also match the pilot's pattern
    (`modem.PILOT_PATTERN`): repeating from frame to frame alone, any steady
    tone, CW key-down or Hand read as pilots. With it, at 3 s: Hand-like
    hold 15 -> 3 s, missed-preamble data 46 -> 38, CW 19 -> 18; true bursts
    received 4482 -> 4511, lost ones that decode offline 5 -> 1.
- **Unconfirmed CPM early locks:** a CPM lock taken on the front block and
  first header copy is looked at again once its mid block and second header
  copy are in (`cpm.confirm`: their tone LLRs at the locked word's rows and
  tones). Under `cpm.CONFIRM_LLR` (-2) the burst is not there: it is reported
  lost and let go. A CPM lock was never checked again, and held replies to
  the end its word claimed (c16r25: up to 82 s). Locks read from both copies
  (late, mid block, expected slot) have had their look. A burst that fades
  through its second copy reads about 0 and is kept.
  scripts/cpm_confirm_study.py (2026-11-10, 3000 bursts a grid, AWGN/MPP/MPD
  from the floor to 12 dB over it): of 7530 true early locks 18 read under
  -2, none of which decoded whole (5548 did); bursts that stop after their
  first copy are let go 89% (c16r25), 97% (c8r50), 99.9% (c32r62) of the time,
  locks on a burst's data 98.5-100%.
- **Limits:** a waiting peer holds through an ID 93% of the time or more down
  to -8 dB key-down SNR (PEP, 2500 Hz) on AWGN and -6 dB on MPP/MPD (half at
  about -10 dB); below that the peer's turn may cost a timeout and a retry. A strong steady carrier 100-300 Hz off 1500 Hz hides an
  ID (every window reads elsewhere). CwSense sees +-60 Hz of mistuning.
- **Version:** a v4 caller does not hold for a CW ID ahead of the callee's
  turn: it times out under it and keys over the reply. Session version 5.
- **Measured** (scripts/cwid_study.py, 2026-10-28):
  - CwSense on 1200 s of noise: never active. On 4 bursts of every mode at
    30/10/0/-5 dB, AWGN/MPP/MPD: active only in n4 and n10 near their floor
    (-5 dB: up to 1.8 s over 4 bursts) and moments in ack-1f, fsk16r25.
  - 120 IDs in noise (15-30 wpm, -5 to 30 dB): the receiver alone locked 13
    headers on them (none on the same length of noise); an Engine kept 1.
  - Paired whole sessions (speedtest's path, both ways, 20 kB, 12 seeds at
    AWGN 0, MPP +6, MPD +10, MPG +3 dB PEP in 3 kHz): CwSense on, CW ID off,
    against no CwSense: median +0.0 s, timeouts 32 vs 33. CW ID only, every
    60 s: +30 s median (the IDs' own airtime), timeouts 42 vs 32 (10 in 470 IDs).
  - Airtime: one ID, about 4.5 s at 20 wpm, per station per 10 minutes
    (0.75%), and one more each at the end.
  - Keyed-run rule (2026-11-10): the hits in CwSense's 1 s must form at
    least 2 runs, none over 320 ms (a dash at 15 wpm is 240 ms), since a
    steady carrier's start or end is one long run. Hand-like 8-FSK (6.25 Hz,
    4 bursts a cell) at 1470/1530 Hz was active 5.1 s at 20 dB, now 0.3 s;
    3.9 (AWGN) and 7.0 (MPG) s at 5 dB, now 1.4-2.4 and 3.7; about 10 s at
    -5 dB, now about 7: noise splits the tone into short runs, which the rule
    can't tell from keying. ID holding and every mode's burst cells unchanged.
  - Floor after a mute (2026-12-28): on a station whose receive audio is zeros
    for 0.4-0.5 s after its own transmission, the floor started at nothing and
    rose too slowly, so no ID was heard and the station keyed over two of them.
    Synthetic, on the same audio (48 IDs a cell, 0.45 s of zeros or of noise
    40-80 dB down, the ID 0.3 s later): held through 0 before; now 88-92% at
    -8 dB key-down on AWGN (98% without a mute) and 90-100% from -4 to 50 dB
    (the same without).
    - Steady carriers at 1500-1650 Hz, 6-40 dB over the noise in 50 Hz: active
      0.03% of the time with a mute, 0.04% without. Fading ones (MPP, MPD):
      3.9 and 5.5% with, 4.0 and 5.6% without, 1.1 and 1.2% before.
    - 477 bursts (53 modes, AWGN/MPP/MPD) a cell, after a mute: active 4.3 s in
      all at -5 dB (4.0 without a mute), 0.2-0.3 s at 0 and 10 dB, 0.7 s at 30
      and 1.2 s at 50. A strong burst starts the floor over too, mute or not:
      without one, 0 -> 0.9 s at 30 dB and 0 -> 1.2 s at 50, all inside the
      burst.
    - The jump must last 0.2 s: at one window, crashes of static 35 dB over the
      noise, one a second, hid 94% of IDs at -4 dB. At 0.2 s nothing changes
      under crashes of 20-150 ms.
    - A mute less than 30 dB under the band noise is not covered.

## 8. Gear-shift loop (summary; details in data2g/arq/policy.py)

1. The receiver predicts P(decode) per candidate submode, using the link predictor on
   its measured features plus the survey.
2. It recommends the mode and size that maximize expected goodput for the peer's next
   burst, within the session's bandwidth cap.
3. The sender follows the recommendation, but can be more conservative when its own
   timeout history says the reply path is failing.
4. For an up-shift to a wider band, the receiver first asks for a sounding reply in
   that band (`sound`), and recommends it only if the reply measured well.
   (Not implemented yet.)

As built (data2g/arq/policy.py):

- **Post-decode data-aided MER (`phy.data_mer`, issue #290):** repeating low-PAPR
  pilots absorb transmitter audio-path distortion into the channel estimate `h`,
  while higher-PAPR data symbols take it as noise. After decoding an OFDM burst,
  `ModemRx.measure_data` measures the data-cell residual variance `|y - h*x|^2`
  using exact re-encoded symbols for decoded slots and a strided top-K
  Gaussian-mixture EM (at most `MER_MAX_EM_CELLS = 1024` cells, `MER_EM_TOP_K = 12`
  nearest points, `MER_EM_ITERS = 6`) for undecoded slots. It attaches `mer_db`
  (2500 Hz reference bandwidth) and, when the data-cell variance exceeds the
  pilot-predicted baseline (`n0_k + mse + clip_ratio * |h|^2`) past `MER_DEADBAND_RATIO = 1.35`
  (or `1 + 3 / sqrt(N)` on short bursts), adds the excess `delta * |h|^2` into the
  shifter's `snr_est` and `mi_*` (via `GearShifter.update_measured`). Raw pilot
  `snr_est` for `SN`, `REF`, `BCAST HEARD`, `_energy` flooring and recordings is
  unchanged. FM's data on movable bands have none of this: their S/N, carrier by
  carrier, is over noise and distortion both. On FM's other modes (`predictor.fm_outcome`), same-band candidates also cap their
  effective SNR by their constellation's MIESM equivalent SNR from `mi_*` plus
  `FM_MER_OFFSET_DB` (2.0 dB, matching the 15 kHz IF filter's offset in
  `mode_thresholds.json`), catching frequency-selective rolloff alongside
  nonlinear distortion. `DATA2G_DATA_MER=0` disables it (Python and native) for
  paired studies.
- The predictor sees the peer's last two bursts, not one. One burst can't tell a steady
  channel from 0.1 Hz fading. Two can: average them, or read the change between them.
- Online correction: after each peer burst, the receiver compares what decoded with the
  P it predicted for that mode: whether the burst was usable (its control decoded)
  against P(usable), and the decoded fraction of its first-transmission data codewords
  against P(codeword). Each moves a logit bias per submode by the difference, bounded at
  ±6 (`BIAS_MAX`; a family-wide bias, bounded at ±3, came first).
  This absorbs what the predictor gets wrong on the actual link.
- Switching away from the mode of the peer's outstanding codewords (`RxSide.submode`)
  abandons them (§4):
  - Decoded out-of-order codewords buffered above the cumulative ACK (`RxSide.buf`) must
    be re-sent, so switching away subtracts their payload bytes from a candidate's
    expected turn yield.
  - Undecoded codewords whose soft bits are stored for HARQ combining (`RxSide.harq`,
    issue #360) still take a resend slot next turn either way, so staying in `cur`
    credits its first $\min(U, n - c)$ data slots with their RV1+ combining gain
    $\max(0, p_{\text{comb}} - p_{\text{rv0}}) \cdot \text{pb}$ (before the
    `min_success` gate), where $p_{\text{comb}}$ evaluates `q_cw` under the effective
    per-cell SNR boost of the exact mother-buffer slice MI (`predictor.harq_boost_db`,
    `HARQ_IR_LOSS = 0.06`, capped at 8 dB and quantized to `HARQ_BOOST_STEP_DB = 0.25` dB).
    `DATA2G_HARQ_CREDIT=0` disables it in Python for paired A/B studies.
  - Measured on `master` (`scripts/loss_study.py`, `shift+cpm`, `DATA2G_PEP_REF_DB=5`,
    `--dd-budget inf`, 24 paired seeds 0..23 x 600 s; delivered bps): `awgn/slow +4` +5.5%
    (SE 0.5, 24/0),
    `mpp/slow 0` +5.2% (1.0, 21/2), `mpg/slow +8` +4.7% (1.5, 18/6), `mpd/slow 0` +4.6%
    (2.1, 15/8), `mpp +4` +4.6% (1.2, 18/4), `mpg +8` +4.1% (1.0, 20/3), `mpg -4` +3.9%
    (1.4, 18/5), `mpg +4` +3.7% (1.1, 20/4), `mpp -4` +3.1% (0.9, 18/2), `mpp -6` +2.7%
    (1.5, 7/2); `mpd -6/0/+8` +1.2..+1.5%; steady `awgn -8..+8` and floor `mpp/mpd -10`
    +0.0% (no cell negative).

- **Single carrier (issue #609).** In a session where both ends have them (`CAP_SINGLE`, §7) the single-carrier modes
  are candidates like any other, `sc24` at 2400 Hz and `sc5` at 500 and 1200 (`modes.single_band`): the outcome model knows them, and one rule below treats them apart.
  - A single-carrier burst's readings are kept as `w48-16qam-r1/2`'s sent at the same peak would be (`SINGLE_AS`), one
    scale for the shifter's rules. The model is told the band they came from (`s24`, `s5`).
  - Interference over part of the band: OFDM leaves out the carriers it hits and reads its SNR on the others, a single
    carrier has it on every symbol. An OFDM burst's readings say how much louder the noise is over each single-carrier band
    than what its SNR is over (`phy.uneven_db`), and those modes are predicted at that much less. Runs of up to 4 loud
    carriers don't count: a steady carrier, which a single-carrier receiver takes out. 400 Hz of noise at the band's edge,
    5 s on and off, awgn, mpg, mpp and mpd at +4 to +16 dB: +1.5 to +6% (SE 1 to 3, seeds 83000+, 24 x 600 s). Without
    interference nothing changes.
  - `sc24` measured (`scripts/loss_study.py`, native modem, `DATA2G_PEP_REF_DB=5`, `--dd-budget inf`, 12 paired seeds
    32000..32011 x 600 s that nothing was tuned on; delivered bps with the switch on against off, standard error in
    brackets):

    | Channel | Gain by cell SNR |
    |---|---|
    | awgn | -18: -5% (3), -14: 0% (1), -8: +44% (9), 0: +67% (0.5), +4: +101% (0.6), +10: +70% (0.2), +20: +30% (0.6) |
    | mpg | -4: +68% (6), 0: +86% (5), +10: +56% (2), +20: +33% (2) |
    | mpp | -12: -2% (4), -6: +105% (10), 0: +118% (5), +10: +54% (2), +20: +46% (1) |
    | mpd | -13: +3% (1), 0: +116% (6), +5: +128% (2), +10: +70% (0.9), +20: +102% (5) |
    | nvis-d | 0: +183% (9), +10: +170% (6), +20: +369% (7) |
    | 3 / 4 / 6 Hz, 3 ms | +4: +96% (7) / +63% (2) / 0% (1); +12: +3% (2) / +1% (0.5) / -1% (2) |
    | hilat-m, hilat-d, lowlat-d (10 to 30 Hz) | within 2 standard errors of 0 at 0, +10 and +20 |
  - It loses on `mpp` and `mpg` at -8: -7.0% (1.9) and -5.0% (2.4) over 60 seeds, 6 to 8 bps of 113 to 124.
    `sc24-4-r1/6` goes from working to failing within about 2 dB there, less than the readings tell on a fading path,
    and a lost burst costs 11 s and a robust poll.
  - Chat messages of 2 to 60 bytes: 1.4 to 1.8 s each on average (`scripts/chat_probe.py`, 12 seeds, awgn, mpg, mpp
    and mpd at 8 and 14), against 1.7 to 1.8 s with the switch off, and 1.8 to 2.6 s on `nvis-d` against 5.2 to 5.4.
  - Those chat figures are without fronts (`docs/universal-front.md` §4). The table is with them: leaving them off adds 0.9%
    on average (36 cells, seeds 30000+), and takes 0.1 to 0.4 s off a chat message.
  - `sc5` measured the same way, 12 paired seeds 38000..38011 x 600 s that nothing was tuned on, single carrier on, estimator
    `lite`, against the model before it, which did not know the modes. A 500 Hz session:

    | Channel | Gain by cell SNR |
    |---|---|
    | awgn | -18: +4% (6), -14: +7% (4), -8: +64% (0.6), 0: +4% (0.3), +4: +12% (1), +10: +4% (1), +15: +5% (0.2), +20: -6% (2) |
    | mpg | -8: +90% (6), -4: +37% (4), 0: +21% (4), +10: +15% (2), +20: +3% (1) |
    | mpp | -14: -6% (3), -12: +10% (3), -8: +109% (5), -6: +56% (5), 0: +40% (3), +10: +17% (2), +20: +3% (1) |
    | mpd | -13: -3% (2), 0: +39% (4), +5: +45% (1), +10: +26% (2), +20: +65% (2) |
    | nvis-d | 0: +119% (6), +10: +167% (2), +20: +238% (7) |
    | hilat-m (10 Hz) | 0: -23% (6), +10: -11% (6), +20: +6% (6); 49 to 132 bps |
    | hilat-d, lowlat-d (30, 10 Hz) | within 2 standard errors of 0 |

    The mean of 39 cells is +22%. At 1200 Hz it is +3.4%, where `w` carries most of it and `sc5` helps under -6 dB, and at 2400 Hz
    +0.1%. With single carrier off the new model is level with the old: +0.6% at 500 Hz, -0.2% at 2400.
  - 500 Hz chat messages (`CHAT_PROBE_CAP=0`, 16 paired seeds x 900 s): mean delay down 9.2 s on `mpp` -6 (16.9 to 7.8), 6.9 on `mpg` -4,
    3.7 on `awgn` -8, 2.4 on `nvis-d` 8 and 1.9 on `mpp` 0. No cell of 14 is slower.
  - The 256-point modes (`sc24-256-*`, `sc5-256-*`) with the model that knows them, as installed, against the one before (k3s), single carrier on,
    `lite`, 12 paired seeds x 600 s that nothing was tuned on (52000+, 53000+; 51000+ for `awgn` +25 and +30 and `mpg`, `mpp` +30 at 500 Hz):

    | Session | Gain by cell SNR |
    |---|---|
    | 2400 Hz | awgn +20: +12% (0.4), +25: +36% (0.3), +30: +36% (0.1); mpg +25: -4% (1), +30: +18% (1); mpp +25: 0% (1), +30: +32% (1) |
    | 500 Hz | awgn +12: +10% (0.4), +15: +38% (0.4), +20: +31% (2), +25 and +30: +22% (0); mpg +20: +14% (2), +25: +26% (1), +30: +21% (0.4); mpp +20: +17% (2), +30: +30% (3) |
    | 1200 Hz | awgn +20: +23% (1), +25: +22% (0); mpg +20: +10% (3); mpp +20: +23% (2) |

    Those are k6s's. k7s, the one installed, is k6s with more rows about MPG +25: +1.6% there (SE 0.4, 36 seeds 56000+ to 57100+), level elsewhere (48
    cells, +0.6 and +0.9% on average). Over the 39 cells of the table above: +4.7% at 500 Hz, 0.0% at 2400. 500 Hz chat delay: no cell of 14 slower by more than 2 standard errors, two faster.
    g3s, installed since, is k7s but for bursts read on `sc5`, whose SNR had read 2 to 8 dB high from 10 dB up. With the
    rule above, against k7s and the old readings (seeds 84000+ and 85000+, 24 x 600 s a cell): 500 Hz +0.8% on average of 26
    cells, awgn +18 +9.6% (0.6), nvis-d +20 +2.9% (1.3), mpg -8 -9.5% (2.8; 8 bps); 2400 Hz 0.0% of 37.
  - How they were trained: `docs/outcome-training-data.md` (r4s of #609; k3s; k6s, k7s; g3s).
- **Nod probe (`NOD_PROBE_AFTER`, issue #460).** A CPM reply recommendation the peer nods
  in brings back no measurement to revisit it. Measured in a CPM band, the shifter recommends
  the fsk32r62 reply where the same reading in an OFDM band gives ack-4f. One CPM data burst
  measured before a long burst of mine could set nods (2.9 s a turn against 1.4 s) for the
  rest of the session, with the gap input growing to 105-374 s. After `NOD_PROBE_AFTER` (3)
  nods since the last measured burst, a CPM reply recommendation becomes the cheapest
  non-CPM one. A nod after that (the probe brought no measurement) doubles the count before
  the next probe, and a measured burst resets it.
  - Measured: `scripts/chat_probe.py` winlink, `shift+cpm`, PEP 5, 16 paired seeds × 900 s,
    six cells (awgn +10/−4/−10, mpp 0/−3, mpd −3), mean per-message latency change ± SE over
    seeds.
  - On master: awgn −10 −0.18 ± 0.18 s (1 seed better, 0 worse); the other cells are
    bit-identical.
  - On #458's held reply, which enters the state more often: awgn −10 −2.35 ± 0.71 s
    (12/0), from +2.83 ± 0.94 s against master to +0.47 ± 0.57 s (8/7).

## 8a. T_REPLY only on change (2026-11)

`T_REPLY` (3 B) rides in nearly every control though it changes in about a quarter of
them (§3b's census), and it is what makes the usual OFDM ACK two codewords: the core is
4 B and an ACK mode's codeword holds 4 B, so core + `T_REPLY` is ack-4f x2 (1.62 s) or
ack-1f x2 (0.76 s) where the core alone is x1 (1.05 s, 0.43 s).

- **Unconditional from burst 0.** Keeping `T_REPLY` is part of session version 1 (the
  pre-1.0 `T_KEEP` negotiation TLV is retired). Both ends start with no reply
  recommendation (`None`). A control without `T_REPLY` leaves the peer's last
  recommendation unchanged; changing back to none sends an empty `T_REPLY` (2 B).
- **Rule** (`Station._reply_held`). A station leaves `T_REPLY` out when the peer holds the
  value whichever of its bursts the peer has heard: the last burst of mine it acted on
  left it so (with virtual burst `-1` holding `None` before burst 0), and none since says
  otherwise.
- **Shed.** `T_REPLY` is still among the TLVs a full control sheds (`OPTIONAL_TLVS`), with
  its value going first (an empty `T_REPLY`, a byte less: none, said, and the peer falls
  back to its own reply mode). With not a byte to spare it is dropped altogether: then the
  peer keeps its last value for that burst, what it holds is unknown to me, and my next
  control says it in full.
- **Nods (§3b)** already keep `T_REPLY`; their "kept fields" test compares what the peer
  holds after each control (the value said, the value kept, none; never an unknown one).
  **Primed controls (§3a)**: `T_REPLY` omitted as unchanged once the peer has established a
  recommendation, with `T_REPLY` said (unknown value) and empty `T_REPLY` (none) as
  fallback hypotheses. The expected reply slot listens for the reply mode the peer holds:
  the one said, or where `T_REPLY` was shed, those said since the last burst the peer
  acted on.
- **Measured** (shift+cpm, DATA2G_PEP_REF_DB=5, paired by seed against `DATA2G_KEEP=0`).
  Bulk (`scripts/loss_study.py`, 16 seeds x 300 s, delivered bps): awgn -10 +1.3% (SE
  0.7; 3 seeds better, 0 worse), awgn -6 +3.9% (0.3; 16/0), awgn -4 +4.9% (0.7; 14/0),
  awgn 5 +4.5% (16/0); mpp -6 +6.3% (5.6; 10/4), mpp -3 +6.0% (3.9; 10/5), mpp 0 +2.6%
  (2.5; 10/3); mpd -6 -0.7% (2.7; 4/4), mpd -3 +4.2% (2.0; 10/4), mpd 0 -2.0% (3.6;
  5/10). The steady cells gain; each fading cell is within about two SE. Besides the
  shorter ACK, a data burst's control drops from two codewords to one, a data codeword
  more in the same burst. linksim winlink (`scripts/chat_probe.py`, 24 seeds x 900 s,
  per-seed mean latency of every message): awgn 10 -0.16 s (SE 0.05; 23/1), awgn -4
  -2.65 s (0.41; 23/1), mpp 0 +0.57 s (0.59; 9/15), mpp -3 -2.72 s (1.54; 16/6), mpd
  -3 -2.15 s (0.65; 18/5).

## 9. Host interface (VARA-style TCP)

- **Ports:** command port 8300, data port 8301 (VARA's defaults).
- **CHAT ON / CHAT OFF** (VARA's commands) set this station's objective: latency or
  throughput. A station with chat on sets a `chat` extension (1 byte) in its bursts.
  The peer's shifter, which recommends this station's modes, then minimizes expected
  delivery time of what's queued (short bursts, higher-P modes) instead of maximizing
  bytes per second. The callee's lines go in its wake bursts (§6a), with more wake
  retries than with chat off; the caller's keepalive is the usual 15-30 s (v1 polled
  every 2-4 s instead). Implemented: `T_CHAT` = 12 (empty), `Session.set_chat()`,
  `GearShifter.recommend`, `session.CHAT_WAKE_TRIES`.
  - The objective is the least expected time to deliver what the peer has queued,
    at least a 200 B chat line.
  - With chat on, a data burst carries `T_BUFFER` (2 bytes): the sender's unsent
    queue, only when over 200 B. It's informational only.
  - Without it, a file sent with CHAT ON went out 2 codewords per burst in the
    slowest mode that fit a line.
- **Commands:** MYCALL, LISTEN ON/OFF, CONNECT from to, DISCONNECT, ABORT,
  BW500 / BW2300 / BW2750, and CQFRAME call bw.
  - **ACCEPT [host]:port** (Data2G) is LISTEN ON with the session's data on a
    connection Data2G makes to host:port (default: the address the command client connected from) when it answers a call,
    instead of the data port. One session at a time, as with LISTEN.
    - If the connection fails (1 s timeout), the call is refused (CONNECT_NAK 4).
    - When the far end closes it, the session disconnects gracefully.
    - LISTEN ON/OFF, or the command client leaving, ends ACCEPT.
  - **CQFRAME** sends a CQ frame: a control-only burst (frame type SESSION, key 0,
    mask 0) with a `T_CQ` = 13 extension, the packed callsign plus the bandwidth
    cap code. It goes in the robust connect mode for that bandwidth, so at 500 it
    stays inside 500 Hz.
  - It needs no session and makes none. It is refused while a session is under
    way.
  - Any station that hears one, listening or not, notifies its host with
    `CQFRAME call bw`.
  - **HAND** (Data2G: the D2G net's show of hands; waveform in data2g/hand.py,
    design in docs/hand-burst.md, measured on the hand-burst-sim
    branch). Like the BCAST statuses, the hand lines go only to a client that
    has sent DATA2G ON or a HAND command. A command client that leaves
    cancels its waiting Hand and its window.
    - Every burst this station hears becomes a Hand reference, notified
      `REF id end offset snr`: id counts up from 1 (the last 64 stay usable),
      end is the burst's end in host seconds (the sound card's clock), offset
      its measured cfo (Hz, 0 for modes that don't measure one), snr its
      snr_est (dB). A burst whose codewords failed is still a plain REF.
      One whose header was heard but whose receive failed (the bursts behind
      BUSY and `BCAST * MISSED`) is `REF id end offset snr LOST`: end as its
      header claims, offset the header's cfo, snr from power alone (`nan`
      before the noise floor has history). A false lock makes one too. The command port is a separate socket, so a client can't
      tell which KISS frames a REF line belongs to. A KISS client that needs
      the pairing asks for the same line on the KISS port instead
      (SETHARDWARE `REFS ON`, docs/broadcast.md §5): it arrives there as a
      REF frame ahead of that burst's frames. (`RXMODE ON`, there too, adds
      the mode those frames were received in.)
    - **HAND SEND ref tag d channel hex16**: send a Hand (63 payload bits as
      16 hex digits, the top one ignored) in `channel` (40 channels, 6.25 Hz
      8-FSK, 60 Hz apart around 1500 Hz, numbered from the centre out: 0 at
      1470 Hz, 1 at 1530, 2 at 1410, ...), on air d seconds after the end of
      heard burst `ref`, shifted by that burst's offset. `tag` (0-255) and the
      channel seed the Hand's CRC, so it can't answer another net's request,
      and a Hand sent in the wrong channel fails instead of being credited to
      that channel's owner. Channels must fit the BW command's width
      (--kiss-bw doesn't apply): 0-7 at 500 Hz, 0-19 at 1200, all 40 at
      2300/2750. WRONG for a gone ref, bad numbers, a channel outside the
      width, the slot already past, or a Hand already waiting. While one waits, this host starts no CQ, broadcast, ID
      or KISS burst of its own. OK: then
      `HAND SENT c` when it keys, or `HAND DROPPED c` if the radio was busy
      more than 0.5 s past the slot. The host starts the audio early by its
      own TX latency (keying, --tx-lead-ms, the card's output latency), which
      the native host measures on every burst it sends; HAND LISTEN's window
      allows for the listener's the same way.
    - **HAND LISTEN d tag ack channel [channel...]**: open the window d
      seconds after the end on air of the burst carrying the KISS frame sent with
      ACKMODE tag `ack` (its 2 bytes as 4 hex digits): the frame with the
      net's call. Naming the burst keeps a CQ, ID, session burst or another
      client's frame sent first from moving the window (d at least 1: the
      window's head is uncollectable below hand.SEARCH_S, since rx is off
      until the anchor burst ends), lasting the Hand length
      (10.56 s) plus 0.6 s either side, and decode the listed channels
      (the CRC seeded with `tag` and each channel; a channel listed twice is
      decoded once; WRONG for one outside the width, as HAND SEND). A 40-channel round costs a desktop about 0.4 s of CPU;
      `--hand-decoder cheap` on either host takes under half that for
      0.2-0.4 dB (docs/hand-burst.md). While a window is open this
      host starts no CQ, broadcast, ID or KISS burst of its own (session bursts still go;
      the window counts their time as silence). CW ID sensing (§7b) is off
      while the window is open and 1 s after: a Hand near 1500 Hz can read as
      a CW ID at its start or end. WRONG while another listen is
      armed or open. Each Hand decoded:
      `HAND c hex16 snr dt` (snr dB; dt: its start minus the slot, ms, which
      is the answerer's latency for net control to report back). If the
      window's head could not be captured (my own burst ran into it):
      `HAND SHORT ms`, ms of it missed, before
      `HAND END`; an armed listen whose burst never went out gives up after
      30 s with `HAND END EXPIRED`. Send the command before queuing the frame that
      anchors the window: the KISS port may send it at once.
    - **WIDE**, a last word on HAND SEND, LISTEN, OVERHEAR and CALL (HF only,
      issue #505): the round uses WIDE Hands, 12.5 Hz tones in the same 10.56 s,
      for fading too fast for the others (docs/hand-burst.md, "WIDE Hands").
      They have their own 20 channels, 120 Hz apart from the centre out (0 at
      1440 Hz, 1 at 1560, 2 at 1320, ...): 0-3 at 500 Hz, 0-9 at 1200, all 20
      at 2300/2750. Every station of a round uses the same kind: a Hand of the
      other kind isn't decoded. The replies and lines are as without it. WRONG
      on FM, and from a host from before it.
    - **On FM a channel is a time slot**, 1.5 s apart, not a frequency:
      stations that key together on FM are captured, not added. The commands
      are the same; HAND SEND keys in its channel's slot and the windows run
      to the last listed channel's end (docs/hand-burst.md, "FM").
    - **HAND CALL d tag n client FAST|NORMAL|DUP [WIDE]** (HF only, issue #504):
      send a Hand call (data2g/handcall.py), a burst of 3.24, 4.84 or 6.44 s
      whose only job is to open a round, and open the window it asks for:
      channels 0 to n - 1, d seconds after the call's own end. It carries my
      callsign (MYCALL), `tag`, d (1 to 15.5 s, sent to the nearest 0.5), n
      (1 to 40, or 1 to 20 WIDE, within the BW width) and `client` (0-65535, the client's
      own, not read by the host). The form is the sender's choice, reach
      against airtime (docs/hand-burst.md, "Hand calls"); the burst says
      which it is. It goes when a broadcast burst could, ahead of queued
      KISS frames: OK, then `HAND CALLED` when it keys, then the window's
      lines as HAND LISTEN's, `HAND END EXPIRED` if it found no gap in 30 s
      included. One window at a time: WRONG while a listen or a call is
      armed or open (and a HAND LISTEN is WRONG while a call is), for bad
      numbers, and on FM. A host from before calls answers WRONG too: the
      sign to send a frame of the client's own under HAND LISTEN.
    - **A Hand call heard** is a REF like any burst (its end is the call's
      end on air in every form), then
      `CALL id call tag d n client`, and ` WIDE` at the end if it asks for WIDE
      Hands: answer with HAND SEND id tag d, WIDE if it says so. `call`
      is the sender's callsign if it is standard (one or two letters or
      digits, a digit, one to three letters), else `#` and six hex digits:
      the top 22 bits of SHA-256 over it. A call that failed
      its CRC is a `REF ... LOST` alone. From a CALL until its window is over
      (d + 11.16 s after its end, 26.7 s at most) this host starts no CQ,
      broadcast, ID or KISS burst of its own, HAND CANCEL or not; session
      bursts and its own HAND SEND still go. KISS bursts that waited
      take their turn by persistence after it. A host from before calls holds BUSY by
      energy and prints nothing.
    - **HAND OVERHEAR ref d channel [channel...]** (issue #210): a
      bystander's window, for a station that sat out a roll call or couldn't
      copy it. It opens d seconds after heard burst `ref` ends (LOST refs
      too), where the answerers time their Hands, and lasts as HAND LISTEN's.
      Each channel is decoded under any tag: the CRC is linear in its seed,
      so one check per list path tries all 256. Each Hand decoded:
      `HAND c hex16 snr dt tag`. Losing the tag's 8 bits makes a false Hand
      256 times likelier (about 6.7% per channel), so the client checks the
      payload itself. Passive: it holds none of my bursts (they blank the
      capture, as a session burst does a listen's), and my own HAND SEND or
      HAND LISTEN ends it with `HAND END` and goes ahead. It may come late:
      the host keeps the last 30 s heard (`HAND_HISTORY_S`, zeros while it
      transmits), and the window's past comes from there. A window already
      over decodes at once. WRONG for a gone ref, bad numbers, a channel
      outside the width, a slot older than those 30 s, or another window
      armed or open. A window whose head is older than the 30 s gets
      `HAND SHORT ms` before its `HAND END`.
    - **HAND CANCEL**: stops a Hand waiting to go and an armed or open
      listen; the window ends with `HAND END`. Always OK.
  - BW500 caps at 500 Hz. This one matters: it keeps a session inside a 500 Hz
    band-plan segment.
  - The BW command holds for calls answered as well as calls made, from the next
    session on (`Engine.set_cap`). The session gets the lower of the two stations'
    caps.
  - BW2300 and BW2750 set no cap (2400 Hz, the widest band).
  - BW1200 is an extension, not in VARA; a minor feature.
  - **SN** answers `SN snr`: the pilot SNR (snr_est, dB, average power in 2500 Hz,
    as the monitor shows it) of the last burst decoded from the session's peer.
    Only bursts that decode under the session's key count. WRONG before the
    first one, and again once a new session starts. No OK follows.
  - **SN, unasked** (VARA clients, issue #484): VARA sends `SN snr` by itself,
    and VarAC builds its signal reports, its ping reply and its CQ list on it.
    A client that gets no REF lines (neither DATA2G ON nor a HAND command) gets
    `SN snr` for every burst decoded, session or not: the figure its REF line
    would carry, ahead of the line the burst brings (CQFRAME, CONNECTED). A
    burst that is LOST has none. PENDING comes at the header, before the burst
    is measured, so no SN precedes it as VARA's does. A received KISS frame
    goes out on another connection: its order against the SN is not fixed
    (REFS ON pairs them, for clients that know it).
  - **BITRATE** (VARA clients): `BITRATE (level) bps TX` at each keydown in a
    data mode, and `BITRATE (level) bps RX` for each burst decoded in one, just
    before its SN (VARA sends a CQ's or broadcast's at the start of the burst,
    and a session frame's after its SN), in VARA's layout (the rate right-aligned in three columns). bps
    is the payload of a burst of the most codewords over its airtime, MODES'
    figures; level is the mode's rank by that among all data modes, from 1
    (`host.bitrates`). ACK-only modes send none, so a client's speed display
    holds the data rate.
  - **TUNE ?** answers `TUNE dB`: the output volume (TXPOWER's), to the nearest
    dB, where VARA gives its drive level. **TUNE OFF** is OK. There is no tune
    tone: `TUNE -X`, which starts VARA's, is WRONG.
  - **RETRIES** answers `RETRIES n`: the CONNECT retries after the first try
    (default 5, session.CONNECT_TRIES - 1). `RETRIES n` sets them, digits
    only, 0-20: OK, else WRONG. They apply to this command client's later
    CONNECTs, not one under way, and go back to the default when it leaves.
    The first three retries go in ROBUST_CONNECT (fsk16r25-r1/2), ~13 s apart,
    and any after them in ROBUST_WIDE (fsk8w50-r1/2), for fast fading / extreme
    Doppler: nothing is measured before a session. With fewer retries the last
    goes in ROBUST_WIDE, unless it is the only one (RETRIES 1: ROBUST_CONNECT).
  - **DATA2G ON / OFF** marks a client that knows Data2G. Off again when the
    command client leaves. With it on:
    - BUFFER is the plain VARA count (no next-burst credit).
    - CLEANTXBUFFER reports host byte offsets (below).
    - TXPOWER gets the output volume, dB with one decimal (`TXPOWER -1.2`).
      `TXPOWER dB` sets it, -60 to 0 (0 holds a burst's peaks at full scale, phy.full_scale's limiter):
      OK, or WRONG out of range or not a number. Applies from the next audio
      block; the station's own setting (--output-volume, the GUI) is the start.
    - TIMEOUT gets the link idle timeout, seconds with one decimal
      (`TIMEOUT 300.0`): a connected session with no data either way for that
      long disconnects (IDLE). `TIMEOUT s` sets it, any s > 0: OK, else WRONG.
      It applies to the session under way too, and goes back to the default
      when the command client leaves.
    - DISCONNECTED carries a reason word, then detail words for some:
      CLIENT (DISCONNECT, or the command client left), IDLE (idle timeout),
      PEER (the peer's DISC), ABORT, LINK_LOST, LINK_FAILED why, NO_ANSWER,
      PEER_RECONNECTED, and a CONNECT_NAK's BUSY, VERSION (with `min-max` range when
      supplied), NOT_LISTENING, REFUSED, or CAPS (with `0xXX` unsupported `req` mask;
      unknown NAK: REFUSED reason n). CLIENT and IDLE end in
      `unconfirmed` when the DISC was never acked.
    - Data read from the data port before CONNECTED is dropped, so the queue is
      empty at CONNECTED and offset 0 is the first byte written after it. VARA
      queues such data for the session. A client must not write before
      CONNECTED: bytes still in the socket then can't be told apart.
    - The data port is not exclusive: any connection can write into the session.
      For a DATA2G client a second writer is undefined behaviour (its bytes
      shift every offset). Planned: a per-session data port for outgoing
      sessions, like ACCEPT in reverse.
  - **CLEANTXBUFFER** drops queued data. Replies as VARA's: `CLEANTXBUFFER
    BUFFEREMPTY` with nothing queued, `CLEANTXBUFFER FAILED ` (trailing space)
    outside a session, else `CLEANTXBUFFER OK`.
    - Bytes never on air are dropped at once. A record begun on air is finished
      (§9a), so the cut falls at a record boundary.
    - VARA also drops bytes on air but unacked, though the peer may already have
      them. Here they are in limbo: the next ACK past them says they arrived; the
      next exact ACK (§4) says the rest did not, and an abandon drops those.
      No wire change.
    - VARA clients see the limbo gone at once: BUFFER leaves it out.
    - DATA2G ON: host byte offsets since CONNECTED, ranges `[from, to)`, so a
      client can match them to what it wrote without BUFFER arithmetic (data
      still in the socket would skew that).
      - `CLEANTXBUFFER OK drop_from drop_to limbo_from limbo_to`. drop_to is
        every byte Data2G has read (n, below, if that is less); later writes are
        kept. An empty limbo is `drop_from drop_from`. A second clean before the
        limbo settles repeats it.
      - `CLEANTXBUFFER n` drops only bytes before offset n; those from n on,
        read or not, are kept. `CLEANTXBUFFER LATE`, nothing dropped, if a byte
        at or past n is on air or finishes a record begun on air: the client
        retries with a new offset. On OK it can append from n safely. An n
        inside a record splits it (the part from n becomes its own record).
        WRONG without DATA2G ON.
      - Once a non-empty limbo settles: `CLEANTXBUFFER SETTLED from split to`,
        delivered before split, dropped from it. BUFFER counts the limbo until
        then. The ACK that settles it does so at once, and the station holds its
        next burst `REPLY_HOLD_S` (0.25 s) for a write, so a client that waits
        for SETTLED before writing still makes that burst.
      - If the session ends first (disconnect, link lost, ABORT), before its
        DISCONNECTED: `CLEANTXBUFFER SETTLED from split to UNKNOWN`. Before split:
        records acked whole. From it: on air unacked, the peer may have it.
- **Replies and events:** OK, WRONG, CONNECTED from to bw, DISCONNECTED [reason],
  BUFFER n (host bytes the peer has not acked, as VARA counts them; less the
  next-burst credit for VARA clients; when a session ends with bytes unacked,
  the plain count goes once before its DISCONNECTED and stands, unrepeated,
  until the next write or CONNECTED), PTT ON/OFF, BUSY ON/OFF, PENDING /
  CANCELPENDING, and a Data2G-specific `MODE name`; to VARA clients also
  `SN snr` and `BITRATE (level) bps TX|RX`, unasked (above).
- **PENDING:** while listening, a CONNECT header (`docs/pending-header.md`,
  pseudo-submode carrying an FNV-1a callee-callsign hash: 6 bits on `w`, 5 bits
  on `n10`, 3 bits on `c16r25` and `c8w50`) whose hash matches any registered
  MYCALL raises PENDING before the body is read (`--pending`: `all`, the
  default; `robust`/`fsk`, robust connect modes only; `ofdm`, first-try modes;
  `off`). CONNECTED follows if the burst connects; otherwise CANCELPENDING
  follows once it is read, or 3 s past its end. ID, CQ, control bursts and
  non-matching CONNECTs do not raise PENDING.

## 9a. Stream framing

- **Records:** the host byte stream is cut into records of [length 1-255][bytes].
- **Padding:** a zero byte is a zero-length record and is skipped, so a burst's last
  codeword is padded with zeros.
- **Boundaries:** padding only ever falls between records. That keeps re-slicing after
  an abandon exact: the receiver's stream is the concatenation of delivered codewords
  in seq order.
- **Compression (`T_COMP`, session version 2; primed dictionary, version 3):**
  - A compressed codeword is raw deflate (no header) of the stream bytes it carries,
    zero padded. Deflate is primed with a fixed 4 KB dictionary
    (`frames.ZDICT`, built from C4 web text by `scripts/build_zdict.py`), then the last 4 KB (`frames.HIST`) of the stream as delivered
    before it: raw codewords with their padding, compressed ones inflated.
  - The receiver delivers in seq order, so it always holds that history. It inflates at
    delivery; a codeword that won't inflate fails the link (protocol error).
  - The flag is part of the codeword's CRC identity (§2), so a codeword decoded
    under the wrong flag fails its CRC rather than delivering.
  - The flag is fixed at creation, so a resend carries the same bit. After an abandon
    both ends' history is the stream before A, and re-sliced codewords are
    compressed afresh.
  - The sender compresses only when that carries more than a raw codeword: the longest
    prefix that deflates into the payload, found by binary search. Incompressible data
    costs one trial per codeword.
  - A new codeword is compressed only if its bit fits in the control's spare bytes.
  - A resend's bit is sent only while the peer may lack it: until the peer acts on
    the burst that sent the codeword new (its new slots are mapped by `new`, so the
    peer took their bits from it, whether or not the data decoded). The receiver
    keeps flagged seqs until delivery or abandon, and ORs them with the bits. A
    bit still owed is reserved like `rv`, and can cost control space.
  - Measured (tests/test_arq.py harness, 22 B and CPM 20 B control, loaded like
    the gear shifter's): sending the bit on every compressed resend changed the
    control's fit in 3-13% of bursts. Omitting known bits cut that by 67-89%.
  - Measured on text (scripts/compress_study.py): about 1.75x fewer codewords
    at 38-176 B payloads, 2x at 396 B. Codewords compressed on their own gained
    1.0-1.1x on narrow modes. zstd lost to deflate at every size (its frame header),
    and brotli's binding can't take a dictionary.

## 10. State agreement (no jabbering)

Failure mode to design out: two stations that hear each other fine, exchanging bursts
forever without progress, because they disagree about protocol state.

- **Nothing implicit can corrupt.** Every slot's seq, and a data slot's compression,
  is checked by its masked CRC (§2), an inline codeword's by its check (§5a).
  RVs are sent explicitly. Cumulative ACK, burst seq and acted-on are in every control
  word, so each burst restates the sender's view.
- **Progress watchdog.** Progress means the peer's cumulative ACK advanced, or this
  station delivered new bytes. Count turns in which both sides decode each other's
  control words but neither makes progress while data is queued. At 8 such turns,
  enter resync:
  - The sender abandons from its window base with an incremented 8-bit abandon epoch
    (the pre-1.0 `T_RESYNC` TLV and abandon reset bit are retired). The base is
    the receiver's cumulative ACK, which both sides know.
  - It re-slices from there at RV0.
  - The receiver drops every stored soft bit for that direction (the new epoch is in each
    data codeword's CRC mask, so nothing kept from before could combine anyway).
- **Burst seqs can't alias.**
  - Each station numbers its bursts absolutely; the wire carries the number mod 8.
  - It never has more than 7 bursts the peer hasn't acted on. At that limit its turn is
    an identical repeat of its latest burst.
  - So the peer's 3-bit acted-on resolves to exactly one burst in
    [last confirmed, latest]. A reference outside that window disconnects.
  - Plain mod-8 counting let a peer that missed 8 bursts cite an old seq equal to a
    new one. It cleared a pending abandon the peer had never applied, and data was
    corrupted: found by the session stress run.
  - Reusing a seq until confirmed was tried and is also wrong: a reply lost after the
    peer did decode the first version makes one seq name two contents.
- **Bounded failure.** If 3 resyncs in a row make no progress, disconnect and report a
  protocol error to the host.
  - An inconsistency the protocol can't explain also disconnects at once, rather than
    resyncing: a peer cumulative outside [base, next], or an abandon at the wrong
    point. A resync from a state the station can't trust could corrupt.
  - A dead link is bounded too: the 90 s timeout of §6.
  - No path through the state machine runs unbounded.
- **Tests before tuning** (tests/test_arq.py, and scripts/arq_stress.py: 3200 runs
  over a 4x4 loss grid; no corruption, mismatch or fail-safe trip): random loss of
  bursts, control codewords and single codewords; duplicated bursts; and a link that
  dies. Assertions:
  - The delivered stream is always an exact prefix of what was sent.
  - Progress resumes within a bounded number of turns once losses stop.
  - Every run ends in delivery or a bounded disconnect.
- **Reordering** was claimed above until 2026-10 but never tested. The native port's
  fuzz (tests/test_native_fuzz.py: late copies of a sender's previous burst) found
  two ways a late burst corrupted the stream. The slicing identity (§2) and the two
  ACK rules of §4 close them; minimized reproducers are in tests/test_arq.py. Late
  bursts now end in delivery or a bounded disconnect. On air the engine decodes in
  order, so only a crossing repeat can produce one.

## Review decisions (2026-09-24)

1. One control codeword first per burst; overhead to be measured.
2. The 7-bit seq space is fine.
3. BW500 caps at 500 Hz (important). BW2300 / BW2750 mean no cap. BW1200 is an
   optional extension.
4. 6-bit callsign packing is fine.
