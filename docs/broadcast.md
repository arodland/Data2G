# Data2G broadcast

Status: accepted 2026-10-02; implemented in `data2g/kisslink.py` (link) and `data2g/host.py` (commands).

TLDR: KISS grows into named broadcast groups. Each group is a KISS port, opened by a
command on the command port. A group's bursts carry its name in the control codeword,
and every codeword in them, control and data, uses a CRC mask hashed from that name. A
receiver decodes the control without a mask, reads the name and checks the CRC with
its key: no fixed broadcast key, and no trying groups one by one. Port 0 is today's
KISS under the group name "KISS 0", with rate shifting off by default.

## 1. Terms

- **Group:** up to 10 characters in the packed callsign alphabet (A-Z 0-9 / - and
  space, space padded at the end). It names an application, like `APRS` or `CHAT`.
  A group name must not be a valid callsign: that keeps the callsign namespace free
  for addressing (below).
- **Callsign as destination:** a broadcast-mode packet may use a callsign as its
  destination, in place of a group name. This is a way to send non-connected or
  side-channel information to one specific station. It isn't truly broadcast, but
  neither is connected-mode AX.25 over our KISS: the air is shared and every receiver
  can decode it, and the destination only says who it is meant for. A station opens
  its own callsign as a group (`BCAST OPEN call`) to receive such packets. Because
  application groups are never valid callsigns, a callsign destination can't collide
  with one.
- **Group key:** a nonzero 16-bit hash of the packed group (FNV-1a, as
  `session.session_key`).
- **Port:** a KISS port number (1-15) a host has opened for one group. Port 0 is
  always open, on "KISS 0".

## 2. Masks: who can read what

Everything on air is plain: the scrambler is unkeyed (`arq.md` §2), so anyone decodes
and reads any codeword. A mask only decides whose CRC check passes.

- **One key per group, on every codeword:** `ctl_mask(0, i, group key)` for control,
  `data_start_mask(slot, start, group key)` for data: `data_mask(0, slot, key)` with
  the burst's first data slot `start` in the direction byte's spare bits (its
  `epoch` field), so a data codeword also says where the data begins. Port 0's key
  is the hash of "KISS 0".
- **The control checks itself:**
  1. Decode slot 0 once, mask left open (`codes.decode_raw`; the engine does this
     already, for the session's key and mask 0).
  2. Parse the unverified bytes: the header's version must be 3, then the TLVs. The
     group comes from group or group+from; absent means "KISS 0". (A later version,
     or an unknown critical TLV: only the group is read, §3.)
  3. Hash the group to its key and check the CRC (`codes.check`). Polar control
     (CPM) does this per list candidate, each with the group read from it.
  4. Slot 0 alone didn't decode (OFDM: no LDPC candidate converged, plain or with
     its padding pinned; CPM: its header says two control slots): slots 0 and 1
     combined as RV 0 and RV 1 (`ModemRx.raw_pair`, `codes.decode_buffer_raw`), and
     steps 2-3 again on what that reads. A reading from the pair counts only if its
     header's dup bit is set. Bursts whose slot 0 decoded cost nothing more.
  - A wrong decode or another burst type gives a garbage name, and the check fails.
    A false pass is 2^-16 per candidate (CRC-16), as for any mask today.
- **Cost:** one decode per burst, shared with the ARQ and CQ/ID checks, then CRC
  checks. Interest in many groups costs nothing extra: the burst names its own.
- **Filtering:** a receiver checks the control, then keeps the burst only if the
  group is an open port. Promiscuous listening keeps every group's.
- **Data:** checked under the group read from the control. Data from a burst whose
  control was lost never lands on the wrong port.
  - A later control codeword lost (a shifting port's reports spill past
    codeword 0): codeword 0 passed under the group's key, and its header says
    where the data starts, so the burst is that group's and its frames are
    delivered, less the reports (and less the sender's call, unless
    group+from lies whole in codeword 0).
  - Control lost: looked for only when slot 0 didn't decode at all (OFDM: no LDPC
    codeword, alone or paired with slot 1). A slot 0 that decoded but isn't a
    broadcast control is another kind of burst (an overheard ARQ exchange, a CQ),
    not a broadcast whose control was lost, and its data is never decoded. CPM
    (polar control, which always gives a list) has no such test.
  - The receiver then looks for data in slots 1-8, the first that passes
    under an open port's key, trying each first data slot the burst could have
    (1, 2, 3, 4, 6 or 8: 1-4 control codewords, each once or twice; CPM: its header
    says). One decode per slot, then up to 6 x 16 CRC checks each. The slot that
    passes names the key and where the data starts, so the frames are read from
    there, the first data codeword lost or not (§3, Data). A promiscuous listener
    can still read that data, unverified.
  - Every such check is another chance for some other burst's converged codeword to
    pass by luck (CRC-16 on the short LDPC codewords: 1 in 65536), and a pass would
    deliver its bytes as frames. So a slot alone is believed only where one check per
    key was all it took before: slot 1 as the first data slot, a burst's only data
    slot, or the start CPM's header gives. Anywhere else, a later data slot must pass
    under the same key and start too. A burst with its control and all but one
    codeword of a longer data run lost is dropped.
  - The search stops at the first slot that decoded (an LDPC codeword) but is
    neither an open port's data nor the rest of its control (codewords 1-3 at RV 0,
    in slot i or under DUP slot 2i): that is another burst, or another group's. So
    a burst costs decodes past slot 1 only while its slots keep failing to decode.
- **Collisions:** two group names share a key 1 time in 65536. The control's name
  settles it. Control-lost data whose key matches two open ports is dropped, and both
  get a LOST notice (one a false positive): a payload is never misdelivered.

## 3. Burst format

- **Control:** every burst's control, port 0's included, is a 1-byte header
  `[version 4 bits | dup 1 | reserved 1 | n_ctl - 1 (2)]` (version 3), then TLVs, as `frames.Control` without the 32-bit core. Senders clear `reserved` (bit `0x04`); receivers ignore it. The ARQ core's fields mean
  nothing to a broadcast burst, and CPM gives control exactly one 20 B codeword.
  - Version 2 (before 2026-10-25: no dup bit, data framed by 2-byte lengths, data
    masks without the start) isn't read: its bursts are skipped as another kind.
- **What every version keeps** (frozen with 1.0, #466), so that a station can always
  tell whose a broadcast burst is, whatever format the rest of it has:
  - the header byte, `[version 4 bits | dup 1 | reserved 1 | n_ctl - 1 (2)]`;
  - TLVs after it as `[type][length][value]`, then zero padding to the codeword's
    end (or a TLV running on into codeword 1), types 128-255 critical;
  - the group in codeword 0, as group (1) or group+from (2), absent meaning
    "KISS 0";
  - codeword 0 under `ctl_mask(0, 0, group key)`, with its RV 1 copy in slot 1 when
    the dup bit is set.

  A later format may change anything else: more control codewords, other TLVs, the
  data slots' masks and what they hold.
- **A format this station doesn't read:** a control codeword 0 with a version above
  3, or version 3 with a critical TLV it doesn't know, laid out as above and passing
  its CRC under the key of the group it names (`kisslink.addressee`,
  `KissLink._unread`). The burst is that group's and is skipped whole: nothing is
  delivered, its data slots are never decoded or searched as a lost control's (§2),
  and the group's ports get `BCAST n NEWER` in place of HEARD, LOST or MISSED (§5). The log and the monitor name
  the group and the sender. Without this a CPM burst of a later format, whose polar
  control never says "another kind of burst", had its data probed under every open
  port's key.
- **Duplicated control (`BCAST MODE n DUP mode`):** the dup bit set, each control
  codeword goes twice, RV 0 then RV 1 in the next slot, as ARQ's `ARQ_DUP` does; the
  data follows the doubled span, so it starts at slot 2 x n_ctl. A receiver combines
  the two when the first fails alone (§2): about 3 dB on the control on AWGN (LDPC
  IR on OFDM; polar Chase on CPM, whose header announces the second control slot). Off by
  default; it costs one control codeword more per burst (on CPM, one more short
  polar codeword of air time: the data codewords it can carry stay `cpm.MAX_DATA`).
  Broadcast has no feedback, so the sender's host chooses it, unlike ARQ's
  `T_DUPCTL`.
- **TLVs:** types `1..127` are ignorable (unknown types are skipped by length); types `128..255` are critical (an unknown critical type makes the control invalid and drops it). Type `0` begins zero padding.

  | type | contents | when |
  |---|---|---|
  | group (1) | packed group, 8 B | every burst except port 0's (absent means "KISS 0", and its key) |
  | group+from (2) | group and sender, 15 B (120 bits packed together) | in place of group, when the port asks for it |
  | reports (3) | sender hash (2 B), then per station [hash 2 B][mode code << 2 \| size hint] | a port with rate shifting on (§4) |
  | frames (128) | the burst's last frames (Inline frames, below) | OFDM, when that saves a data codeword |

  - group+from on CPM: 1 + 2 + 15 = 18 B, which fits 20 B. Separate group and from TLVs
    would be 1 + 10 + 10 = 21 B, which doesn't fit.
- **Data:** each frame COBS-encoded (Consistent Overhead Byte Stuffing: no zero byte
  left), optionally followed by a 1-byte command tag `0xF0 | cmd` (`0xF1..0xFF`) when
  its KISS command nibble `cmd` is non-zero (omitted for command `0`), and ended by a
  zero byte, back to back, zero padded; one burst carries one group's frames. A frame
  that would start a codeword, the data's first included, gets a zero byte before it.
  - Every valid COBS block walks chunk lengths to the exact end of the segment, never
    leaving a single trailing byte `>= 2`. So a trailing `0xF1..0xFF` after at least
    one COBS chunk unambiguously carries KISS command nibbles `1..15` (such as VARA's
    commands `1` and `2`, issue #283) at 1 byte per frame, while command `0` frames
    (standard KISS, APRS, ACKMODE, native Data2G apps) pay **0 bytes** of overhead.
    Because each frame carries its own tag inside its `0x00`-delimited segment,
    command nibbles survive both control-codeword loss (`find_data`) and mid-burst
    codeword loss, and frames with different command nibbles share one burst.
  - A zero byte in a good codeword always ends a frame, so a failed codeword loses
    only the frames it touches: parsing picks up at the next zero in a good codeword.
  - The zero before a frame starting a codeword puts where it starts in its own
    codeword. Without it, that would be the zero ending the frame before, the
    codeword before's last byte, and a frame whose bytes all arrived would be lost
    with that codeword. A reader skips it as an empty frame.
  - `BCAST n LOST k` counts each run of frames one failed codeword touched as one:
    at least k frames were lost. With frames filling whole codewords, a lost
    codeword holds one frame and k is exact.
  - Cost: `kisslink.framed_len(n, cmd=0) = n + 2 + n // 254 + (1 if cmd else 0)`
    bytes at most, equal when the frame has no zero byte (n + 2 up to 253 bytes for
    command 0, as the 2-byte length it replaced; 259 for a 256-byte frame; 1 more
    for a non-zero command), and 1 more for a frame that starts a codeword. A client
    that wants its frames to fill k codewords each makes them k x bytes-per-codeword
    - 3 bytes long for command 0 (up to 253).
- **Inline frames** (`T_FRAMES`, issue #509): the control is whole codewords in the burst's mode, and
  the header and group use only part of them. The burst's last frames go in that room when that takes
  a data codeword off the burst. A short frame's burst is then its control alone: 1.97 s in place of
  3.12 on `qpsk-r1/5`, 2.28 in place of 3.72 on the n10 modes.
  - **Not on CPM:** a sender never does it there. CPM data often decodes when the control is lost, which an
    inline frame can't, and those modes are for the lowest SNR. In a first look (8 seeds, 6 B frame)
    inlining cost about 1-2 dB on awgn, and about 4 on mpp with `fsk32r62`. A receiver reads `T_FRAMES` in any mode.
  - **Value:** the frames as in the data (COBS, the command tag if its nibble is non-zero), a zero byte
    between two. None ends the last, whose end is the TLV's, and none goes before one: there is no
    codeword to find it in, the control is read whole. At most 255 bytes, a TLV's value.
  - **Sender:** the fewest last frames that fit and leave the fewest data codewords, whole frames only.
    It never adds a control codeword, nor displaces the group or reports. No host command: a KISS
    client sees nothing of it, and acks come as for any frame.
  - **Room**, for one command 0 frame: control bytes - 4, less the group's 10
    (group+from: 17). So 32 B on `qpsk-r1/5`, 9 on `n10-qpsk-r1/5`, 46 on `n10-qpsk-r1/2`; with
    group+from 25, 2 and 39.
  - **Receiver:** these frames follow the data's. One that isn't COBS (its CRC passed, so its sender's
    fault) counts as LOST.
  - **Lost with the control:** the data's frames are still found without it (§2), these aren't, and
    `LOST` can't count them. A burst of the control alone, lost, is a `MISSED`.
  - **Cost:** the control gives up padding the receiver knows, which it leans on at low SNR. Offline,
    a frame's 10% failure point moves up 0.2 dB (awgn) and 0.8 (mpp) on `qpsk-r1/5` with a 20 B frame, 0.3
    and 1.5 on `n10-qpsk-r1/2` with 38 B, against the same frame in a data codeword (300 paired seeds,
    7000-7299, equal average power, group+from).
  - **Critical, and no version change:** 1.0.0-beta3 reads such a burst as one in a format it doesn't
    know (`NEWER`) and skips it whole, data included. Earlier betas have no `NEWER`: the frames in the
    control are lost without notice.
- **What fits:** `BCAST MODE` refuses a mode whose control codewords (at most 4) can't
  hold the port's control: the header, its group TLV, and on a shifting port a
  reports TLV with at least its sender.
  - group+from on a shifting port (1 + 17 + 4 = 22 B) doesn't fit CPM's 20 B.
  - group+from (18 B) doesn't fit the 4 B codewords of the ACK modes, even 4 of them.
  - A plain group fits every mode, shifting or not.
- **Control lost** (§2): the data codewords' masks say where the data starts, so a
  burst is found whatever its control's length, DUP or not.
- **A 256-byte frame on every mode** (but the 4 B ACK modes): a burst grows past its
  size class to carry its first frame, up to what its header can say
  (`kisslink.next_burst`), and receivers take a header that long:
  `engine.receive_accept` raises each OFDM submode's max codewords to hold 4
  control codewords, sent twice, and a 256-byte frame (including a non-zero command
  tag) framed as a burst's first (8 + ⌈261 / bytes per codeword⌉). CPM's 8 data
  codewords hold 304-464 B whatever the control.

## 4. Modes and channel access

- **Transmit mode:** every port, port 0 included, has one, set by the host at any time
  between frames (it applies to frames sent after it). Receiving decodes every mode,
  whatever a port's transmit mode. The default is the cap's robust broadcast mode
  (`kisslink.BROADCAST`).
- **Rate shifting, off by default:** `BCAST MODE n AUTO mode` turns it on for port n,
  any port, with `mode` as the fallback.
  - A connected-mode AX.25 frame goes in the mode its next hop has reported for us
    lately. Anything else goes in the fallback: UI frames, non-AX.25, a station
    without a fresh report. One-to-many traffic can't be shifted from reports.
  - The port's bursts carry the reports TLV.
  - `BCAST MODE n mode` turns it off again: no reports sent, reports heard ignored,
    and frames never parsed as AX.25.
- **One queue for all ports:** the next burst takes the first queued frame's port and
  mode, then every queued frame of that port that fits. KISS p-persistence and
  SLOTTIME apply to all ports. Broadcast still goes only between ARQ sessions.
- **Channel access:** a queued burst waits while a burst is locked, and also while a
  Data2G burst is on the air that we never locked: one that began while we were
  transmitting, or under another burst (`Receiver.data2g_on_air`).
  - Missing those, two stations that each missed the other's start talked over
    each other, and every later station joined in.
  - OFDM: the frame pilots, folded over the last 1.75 s, must peak at one frame
    phase and verify against the band's known pilot pattern (`modem.fold_verify`).
  - CPM: over the last 3 s, per-bin median-whitened tone energies must stand out
    over the active noise floor across multiple tones (`cpm.presence`), resisting
    steady/fading/intermittent carriers, band-limited QRM and narrow SSB passbands.
  - Noise, carriers, CW, Hands and non-FSK interference don't hold it
    (`scripts/presence_study.py`). The hold ends about 2-3 s after the burst does.
  - It is bounded by `--kiss-busy-limit` (60 s) like any BUSY.
  - A head of a newer station's mode that states how long to stay off the channel holds them too, to the end it
    states (at most 120 s) and past that limit (docs/universal-front.md section 6).
  - The host reports it as BUSY too, with nothing locked, so VARA clients wait as well.
- **One PTT for the queue:** nothing is heard between queued bursts, so they all go
  back to back on one key-up, and every frame's ack comes when the last has gone.
  While a HAND LISTEN waits for its named frame's burst, each burst goes alone: the
  window opens at that burst's end, and nothing of mine may run into it. A HAND CALL
  goes ahead of the queue, and a Hand call heard holds it until that call's window is
  over (arq.md §9).

## 5. Host interface

One integrated server: the command, data and KISS ports always run (the `--vara` /
`--kiss` flags go). Commands go on the command port, replies as for VARA's (OK / WRONG):

| command | reply | does |
|---|---|---|
| `BCAST OPEN group [FROM call]` | `BCAST PORT n` | opens a port; FROM sends group+from |
| `BCAST CLOSE n` | OK | |
| `BCAST MODE n mode` | OK / WRONG | that port's transmit mode for later frames, within the KISS cap, and not a single-carrier one with single-carrier modes off (turning them off moves a port in one to the cap's robust broadcast mode); any time between frames, never filters decoding. Rate shifting off (the default) |
| `BCAST MODE n AUTO mode` | OK / WRONG | rate shifting on for that port, `mode` the fallback (§4) |
| `BCAST MODE n [AUTO] DUP mode` | OK / WRONG | as above, with each control codeword sent twice (§3). Flags in either order, each once; a `BCAST MODE` without DUP turns it off |
| `MODES` | one `MODE ...` line per mode within the KISS cap (the single-carrier ones only with single-carrier modes on), then `CHANNELS c...` and one `THRESHOLD name dB...` per mode (same order), then OK | MODE: name, bandwidth Hz, bytes per codeword, max codewords a receiver takes, airtime at 1 and at max codewords. CHANNELS: the threshold columns (awgn mpg mpp mpd). THRESHOLD: 10% codeword failure SNR per channel, as in `codes_data/mode_thresholds.json`, `-` where never reached |

Statuses go to the command client once it has sent a BCAST command, port 0's and
MISSED included, so a VARA client that never does (Pat) never sees one. When the
client goes, its ports close and port 0 is back to its defaults (fixed mode, the
cap's robust broadcast mode). A group may be several words in `BCAST OPEN`; opened
twice, both ports get its frames. `MODE` lines read `MODE name bandwidth-Hz
bytes-per-codeword max-codewords seconds-at-1 seconds-at-max`.

The largest frame a port can send in a mode, from its `MODE` line: the largest n
with `framed_len(n) + 1 <= (max-codewords - c) x bytes-per-codeword` (the 1: the
zero before the data's first frame), where c is the
port's control slots: OFDM, its control codewords (1 unless the header, group TLV
and reports outgrow one, as reports on a shifting port can; at most 4), twice under
DUP; CPM, 1 (its max-codewords counts the data and one control: a second control
copy is extra). A client that wants one number per mode takes c = 4 (8 under DUP).
Up to 253 bytes, that is n + 3: one byte more than before. A 256-byte frame always
fits but on the ACK modes (§3).

Every `BCAST` status line has one shape, frozen with 1.0 (#468), so that lines can
gain fields and new kinds can be added without breaking a client:

`BCAST <port|*> <WORD> <positional words> [key=value ...]`

- Positional words never contain `=`. Keys are lower case (`[a-z][a-z0-9_]*`),
  values have no spaces, and they come after every positional word, in any order.
- A client ignores a `WORD` it doesn't know, and a key it doesn't know.
- The keys sent so far: HEARD's `mode` and NEWER's `ver`.

- `BCAST n HEARD [call] snr mode=name`: a burst's control checked for port n (call from group+from).
  Its frames follow on the KISS port. It's known only at the burst's end: the receiver
  decodes whole bursts. `snr` is the burst's pilot SNR (dB, average power in 2500 Hz,
  as the monitor shows it), always the last positional word: a callsign always has a
  letter. `mode` is the burst's mode, named as in a `MODE` line
  (`BCAST 3 HEARD K2XYZ 12.5 mode=qpsk-r1/2`), the same as the KISS port's `RXMODE`.
- `BCAST n NEWER [call] snr [ver=N]`: a burst for port n's group in a format this
  station doesn't read (§3), most likely from a newer Data2G. No frames follow, and
  nothing else is said of the burst. `call` and `snr` as in HEARD. `ver=N` is the
  control's version when that is above this station's (3); it is absent when the
  version is the same and the cause is a critical TLV this station doesn't know.
  An app can use it to tell its user that the group has traffic this version can't
  show.
- `BCAST n LOST k`: the burst is the port's (control checked, or data under its key),
  but k frames were lost. Frames that rode in a lost control (§3, Inline frames) can't be counted.
- Control lost: if a data slot passes under an open port's key, the burst is that
  port's (HEARD / LOST as usual; an ambiguous key as in §2 Collisions). Control and
  all data lost can't be tied to a port: the frozen 16-bit PHY header has no room for
  a group. Every open port gets a `BCAST * MISSED submode n_cw [snr]` hint; it may be
  another group's burst. `snr` is the in-band energy over the burst against the noise
  floor, on HEARD's scale; absent until a noise floor is known (a few seconds after
  start). Receiver AGC can pull it low under strong signals. Only outside an ARQ session: during one, a lost burst is
  most likely the peer's.

**SetHardware.** KISS has only 4 bits of command, so Data2G's own KISS extensions share
SetHardware (command `0x06`). The payload's first byte says which kind it is:

| first byte | direction | contents |
|---|---|---|
| `0x20-0x7E` | app to host | ASCII text, a command line: `MODE ...`, `REFS ON` / `REFS OFF`, `RXMODE ON` / `RXMODE OFF` and `RXFROM ON` / `RXFROM OFF`, below. Never assigned as a subcommand, so another TNC's text dialect is logged and ignored |
| `0x11` REF | host to app | a heard burst's Hand reference: the ASCII text `REF id end offset snr` follows, below |
| `0x12` RXMODE | host to app | the mode of the burst whose frames follow: the ASCII text `RXMODE mode` follows, below |
| `0x13` RXFROM | host to app | the sender of the burst whose frames follow: the ASCII text `RXFROM call` (`RXFROM` alone if the control names none or was lost) follows, on the group's port, below |
| the rest | | unassigned. A new binary subcommand takes the next free byte from `0x14` up, and a row here |

The host logs and ignores a SetHardware frame it doesn't know. Host-to-app subcommands go
only to clients that asked for them, so a client that never asks sees none.

A KISS client can set its port's mode itself, e.g. as a TNC init command: KISS
SetHardware (command `0x06`, the port in the high nibble) with the ASCII text `MODE
[AUTO] [DUP] mode`, as `BCAST MODE n` takes it (case-insensitive, trailing CR/LF/NUL
ignored). Port 0 is always open; others must be opened first. KISS has no reply: a bad
one is logged and changes nothing. Port 0 goes back to its defaults when a command
client disconnects, as above. Port 0 as hex: `C0 06 4D 4F 44 45 20 <mode> C0`.

A KISS client can get each heard burst's Hand reference (`arq.md` §9) on the KISS
port itself, in order with the frames: SetHardware `REFS ON` (any port; `REFS OFF`
stops it), per connection. The payload splits on NUL, HT, LF, CR and space only, is
upper-cased, and must be exactly two words: `REFS ON` or `REFS OFF`; extra words and
a 0x1c-0x1f inside a word match nothing. Each decoded burst then sends that client a REF frame:
SetHardware (`0x06`) on port 0, subcommand byte `0x11`, then the ASCII text `REF id
end offset snr` as the command port's REF line has it. It comes ahead of the burst's own data frames, so the frames
that follow it until the next REF are that burst's. Bursts with no frames for KISS
(ARQ, CQ) get a REF frame too. Clients that never send `REFS ON` see nothing new.
As hex: `C0 06 52 45 46 53 20 4F 4E C0`.

A KISS client can learn the mode each frame was received in (issue #454): SetHardware
`RXMODE ON` (any port; `RXMODE OFF` stops it), per connection, read as `REFS ON` is:
exactly the two words. Each burst that has a frame for a KISS port then sends that
client an RXMODE frame ahead of those frames: SetHardware (`0x06`) on port 0,
subcommand byte `0x12`, then the ASCII text `RXMODE mode`, the mode named as in a
`MODE` line (`RXMODE qpsk-r1/5`).

- **Which frames:** a data frame's mode is that of the last RXMODE frame before it.
  All of a burst's frames follow its one RXMODE frame, whatever their ports.
- **Which bursts:** only those with a frame to deliver. ARQ, CQ and other groups'
  bursts, and bursts whose frames were all lost, send none.
- **With `REFS ON` too:** the burst's REF frame, then its RXMODE frame, then its
  frames.
- **More words may follow the mode** in a later version: a client reads the second
  word and ignores the rest.
- KISS has no reply, and a host without this logs `RXMODE ON` as a bad SetHardware:
  its client just never gets an RXMODE frame. Clients that never send `RXMODE ON`
  see nothing new.

As hex: `C0 06 52 58 4D 4F 44 45 20 4F 4E C0`; a frame heard in `qpsk-r1/5` then
arrives as `C0 06 12 52 58 4D 4F 44 45 20 71 70 73 6B 2D 72 31 2F 35 C0`, then the frame.

A KISS client can learn who sent each frame: SetHardware `RXFROM ON` (any port; `RXFROM
OFF` stops it), per connection, read as `REFS ON` is. The command port's `BCAST n HEARD
call` says who sent a burst, but on another socket, so a client can't safely match it to
the frames. Each burst that has frames for a KISS port then sends that client an RXFROM
frame ahead of them: SetHardware (`0x06`) on the group's port, subcommand byte `0x13`,
then the ASCII text `RXFROM call`, the sender as the burst's control names it (`RXFROM
VE3/W1AW`). If the control names no sender (its group was opened without `FROM`), or
was lost but data decoded under the group's key, the text is `RXFROM` alone: the sender
is unknown.

- **Which frames:** a frame's sender is that of the last RXFROM frame before it on its
  port. An app that leaves the sender's call out of its frames (it is in every control
  with group+from) reads it here; one that gets `RXFROM` alone can't tell whose the
  frames are.
- **Which bursts:** as RXMODE's. Each port gets its own RXFROM frame. Order: REF,
  RXMODE, then per port RXFROM and its frames.
- **More words may follow the call** in a later version: a client reads the second word
  and ignores the rest.
- KISS has no reply, and a host without this logs `RXFROM ON` as a bad SetHardware: its
  client just never gets an RXFROM frame. Clients that never send `RXFROM ON` see
  nothing new.
- **Leaving your call out of your frames:** only on a port opened with `FROM`, and only
  if every client that receives them is known to use RXFROM. Getting RXFROM frames
  yourself shows that your own host sends them, not that the other stations' do. Even
  then, a burst whose control is lost arrives with no sender.

As hex: `C0 06 52 58 46 52 4F 4D 20 4F 4E C0`; a frame from W1AW on port 1 then arrives as
`C0 16 13 52 58 46 52 4F 4D 20 57 31 41 57 C0`, then the frame.

Apps learn when their frames went out through KISS ACKMODE (command `0x0C`, as in BPQ32
and QtSoundModem):

- **Ask per frame:** the app sends `0x0C` (with the port in the high nibble), a 2-byte
  tag of its choosing, then the frame. Plain data frames (`0x00`) get no ack, so apps
  that don't ask see no change. Works on every port, port 0 included. On receive,
  ACKMODE frames are delivered with command `0`.
- **VARA broadcast commands (`0x01`, `0x02`):** KISS frames with command nibble `1`
  or `2` and payload length > 1 byte (standard KISS TXDELAY and P carry 1 byte) are
  sent as broadcast data frames and delivered to receiving KISS clients with the same
  command nibble (§3, Data).
- **The ack:** `0x0C`, the same port, and just the tag, sent on the KISS port to the
  client that sent the frame, when the burst carrying that frame finishes transmitting. Frames sharing a burst are acked
  together, in queue order.
- **Sent, not heard:** an ack means the frame was on the air. One-to-many traffic has
  no receipt; a reply is the app's business.
- **Never sent:** a frame dropped from the queue (its port closed, or too big for the
  port's mode) gets no ack. The opener gets `BCAST n DROPPED k` on the command port,
  so an app waiting on tags knows to stop.

## 6. Not done

- **Ports beyond 15** (KISS SetHardware): 15 groups open at once is plenty until an
  app needs more.
- **Incremental redundancy across broadcast bursts:** later. An app would mark a frame,
  by a KISS extension, as a resend at a given redundancy version; it runs its own
  resends outside our ARQ, and we keep its soft bits for a while to combine. The
  position-only scrambler already lets a resend combine from any slot.
- **ID:** ID frames (`arq.md` §7a) are the application's call. A port with FROM
  identifies the sender of each burst.
