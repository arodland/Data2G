"""The universal front (data2g.front, #375): every HF burst's."""

import numpy as np
import pytest

from data2g import codes, cpm, front, hfchannel, modem, receiver
from data2g.config import FS, PROFILE, SUBMODES

pytestmark = pytest.mark.skipif(PROFILE != "hf", reason="FM omits the universal front (data2g.front)")

LEAD = 4000


def _air(x, snr, cfo, seed):
    return hfchannel.apply_channel(np.concatenate([np.zeros(LEAD), x, np.zeros(FS // 2)]), snr_db=snr,
                                   freq_offset_hz=cfo, seed=seed)


def test_floor_header_code_is_the_frozen_one():
    """The generator is on-air format, frozen with 1.0: a file, not a draw from numpy's stream (which numpy may
    change between versions). A deliberate change is an incompatible one (AGENTS.md section 7)."""
    import hashlib

    G = front.floor_code()
    assert hashlib.sha256(G.tobytes()).hexdigest() == "64235a1823a34655704b40d780b2c140bdf8f82184efd89a93070701f6006353"
    assert len(np.unique(front._words(), axis=0)) == 1 << front.HDR_K


def test_narrow_header_code_is_the_frozen_one():
    """The 200 Hz head's table is on-air format too (#508): a file, as the floor header's."""
    import hashlib

    A = front.narrow_code()
    assert hashlib.sha256(A.tobytes()).hexdigest() == "e48ea47638efc65166250d21249fd821d68580e3150d8f1844e25a78da165f5d"
    W = front._narrow_words()
    assert len(np.unique(W, axis=0)) == 1 << front.HDR_K
    assert (W.min(), W.max()) == (front.NARROW_LO, front.NARROW_LO + front.NARROW_M - 1)


def _narrow(h, snr, cfo, seed):
    return _air(front.narrow_head_audio(h, 1.0), snr, cfo, seed)


@pytest.mark.parametrize("cfo", [-150.0, 0.0, 12.5, 150.0])
def test_narrow_head_reads_back(cfo):
    h = front.FloorHeader(9, 11, True, reserved=1)
    y = _narrow(h, -8.0, cfo, 21)
    hit = max(front.scan(y, narrow=True), key=lambda k: k.lam)
    r = front.narrow_head(y, hit)
    assert r["header"] == h and abs(r["head"] - LEAD) <= front.FLOOR_GRID.T // 8 and abs(r["cfo"] - cfo) < 5
    assert r["score"] > 2 * front.NARROW_LLR
    assert front.narrow_head(y[:LEAD + front.narrow_head_samples() - 400], hit) is None  # not whole yet


def test_narrow_head_is_centred_with_the_floor_grid():
    """The half-bin offset is on-air format: the head's power centres on the floor grid's middle, 1487.5 Hz."""
    g = front.FLOOR_GRID
    f = g.f0 + np.arange(front.NARROW_LO, front.NARROW_LO + front.NARROW_M) * g.rate + front.NARROW_OFFSET_HZ
    assert f.mean() == g.f0 + (g.m - 1) / 2 * g.rate == 1487.5
    x = cpm.tones(g, np.full(8, 7), offset_hz=front.NARROW_OFFSET_HZ)  # the middle tone held, on air
    assert np.argmax(np.abs(np.fft.rfft(x, 2 * FS))) / 2 == pytest.approx(1487.5, abs=0.5)


def test_narrow_head_reads_every_header_and_scores_noise_under_its_gate(monkeypatch):
    for v in range(0, 1 << front.HDR_K, 61):
        h = front._header(v)
        got, score, margin = front.read_narrow_head(_narrow(h, 0.0, 0.0, v), LEAD, front.NARROW_OFFSET_HZ)
        assert got == h and score > 2 * front.NARROW_LLR and margin > 2 * front.NARROW_MARGIN
    noise = np.random.default_rng(1).normal(size=60 * FS)
    T = front.FLOOR_GRID.T
    top = max(front.read_narrow_head(noise, s, 0.0)[1] for s in range(0, len(noise) - front.narrow_head_samples(), 4 * T))
    assert top < front.NARROW_LLR
    y = _narrow(h, 0.0, 0.0, 22)
    hit, = [k for k in front.scan(y, narrow=True) if abs(k.start - LEAD) < T]
    score = front.narrow_head(y, hit)["score"]
    for gate, v in (("NARROW_LLR", score + 0.1), ("NARROW_MARGIN", score)):  # (no word leads by its whole score)
        with monkeypatch.context() as m:
            m.setattr(front, gate, v)
            assert front.narrow_head(y, hit) is None


def test_the_narrow_head_and_the_burst_fronts_do_not_read_as_each_other():
    y = _narrow(front.FloorHeader(9, 11, True), 10.0, 0.0, 23)
    assert not [h for h in front.scan(y) if h.kind == "ofdm" or front.floor_lock(y, h) is not None]
    for sym in (front.floor_head_symbols(front.FloorHeader(1, 3, True)), front.floor_copy_symbols(
            front.FloorHeader(1, 3, True))):
        y = _air(front.tones_audio(front.FLOOR_GRID, sym, 1.0), 10.0, 0.0, 24)
        assert all(front.narrow_head(y, h) is None for h in front.scan(y, narrow=True))


def test_streaming_receiver_reads_a_narrow_head_and_the_burst_after_it():
    """The head is read whatever the feed size, locks nothing, and hides no later burst."""
    h = front.FloorHeader(10, 6, False)
    spec = SUBMODES["n10-ack-4f"]
    x = np.concatenate([np.zeros(FS), front.narrow_head_audio(h, 1.0), np.zeros(FS), modem.modulate([bytes(codes.payload_bytes(spec))], spec), np.zeros(FS)])
    y = hfchannel.apply_channel(x, snr_db=0.0, freq_offset_hz=-21.0, seed=25)
    for n in (160, 1111):
        rx = receiver.Receiver(modem.Accept.of(), cpm_grids=tuple(cpm.GRIDS))
        assert rx.narrow_head is None
        got = []
        for i in range(0, len(y), n):
            got += [d for k, d in rx.feed(y[i:i + n]) if k == "burst"]
        r = rx.narrow_head
        assert r["header"] == h and abs(r["head"] - FS) <= front.FLOOR_GRID.T // 8
        assert [d["header"]["spec"].name for d in got] == ["n10-ack-4f"]
        rx.reset()
        assert rx.narrow_head is None


def test_the_hold_rule():
    """On-air format, frozen with 1.0 (#507): which headers ask for the channel, and for how long."""
    assert len(front.HOLD_S) == 64 and front.HOLD_S[0] == 0.5 and front.HOLD_S[63] == pytest.approx(120.0)
    assert all(1.08 < b / a < 1.10 for a, b in zip(front.HOLD_S, front.HOLD_S[1:]))
    H = front.FloorHeader
    for narrow in (False, True):
        assert front.hold_s(H(9, 15, True, reserved=1), narrow) == front.HOLD_S[63]
        assert front.hold_s(H(13, 1, False), narrow) == front.HOLD_S[4]
        assert front.hold_s(H(0, 0, False, version=1), narrow) == front.HOLD_S[0]  # any mode under versions 1 and 2
        assert front.hold_s(H(15, 2, False, version=2, reserved=1), narrow) == front.HOLD_S[9]
        assert front.hold_s(H(9, 15, True, version=3), narrow) is None  # the escape
    for h in (H(1, 3, True), H(8, 15, False), H(1, 0, False, reserved=1), H(14, 0, True), H(15, 5, False)):
        assert front.hold_s(h) is None  # modes 1.0 knows (whatever the rest says), #504's and CONNECT
        assert front.hold_s(h, narrow=True) is not None  # no mode is known under a 200 Hz head
    for s in (0.5, 2.24, 70.0, 120.0):
        h = front.hold_header(11, s, version=1)
        assert (h.mode, h.version) == (11, 1) and s <= front.hold_s(h) < max(0.51, s * 1.1)


def test_unknown_head_reads_only_heads_this_version_does_not_send():
    g = front.FLOOR_GRID
    for h in (front.FloorHeader(9, 11, True), front.FloorHeader(3, 2, False, version=2), front.FloorHeader(1, 12, False)):
        y = _air(front.tones_audio(g, front.floor_head_symbols(h), 1.0), -8.0, 22.0, 31)
        hit = next(k for k in front.scan(y) if k.kind == "floor")
        u = front.unknown_head(y, hit)
        assert u["header"] == h and abs(u["head"] - LEAD) <= g.T // 8 and front.floor_lock(y, hit) is None
    y = _air(front.tones_audio(g, front.floor_head_symbols(front.FloorHeader(1, 3, False)), 1.0), -8.0, 22.0, 31)
    assert all(front.unknown_head(y, k) is None for k in front.scan(y))


def test_a_front_with_no_header_behind_it_states_no_hold():
    """A pre-1.0 burst's, or one whose header faded: the front alone scores enough for a head, and the best word is
    any of 4096, half of which would hold the channel."""
    g = front.FLOOR_GRID
    read = 0
    for seed in range(40):
        y = np.concatenate([np.zeros(LEAD), front.tones_audio(g, front.FLOOR, 1.0), np.zeros(2 * FS)])
        y = hfchannel.awgn(y, 0.0, seed=seed, s_power=1.0)
        for k in front.scan(y, 0, LEAD + FS):
            assert front.unknown_head(y, k) is None
            read += k.kind == "floor" and front._floor_scores(y, k.start, None, k.cfo).max() > front.FLOOR_LLR
    assert read >= 5  # (heads, but for the margin)


def test_floor_header_bits_round_trip():
    for h in (front.FloorHeader(0, 0, False), front.FloorHeader(8, 8, True), front.FloorHeader(15, 0b1011, False)):
        assert front.FloorHeader.from_bits(h.bits()) == h


def _head(h, snr, seed, cfo=0.0):
    """A floor head alone (its second copy too, if it says dup), starting at LEAD."""
    g = front.FLOOR_GRID
    x = front.tones_audio(g, front.floor_head_symbols(h), 1.0)
    if h.dup:
        x = np.concatenate([x, np.zeros(front.FLOOR_MID_AT - len(x)), front.tones_audio(g, front.floor_copy_symbols(h), 1.0)])
    return _air(x, snr, cfo, seed)


def test_floor_head_reads_every_known_header_and_scores_noise_under_the_gates():
    sent = [front.FloorHeader.from_bits((v >> np.arange(11, -1, -1) & 1).astype(np.uint8)) for v in range(1 << front.HDR_K)]
    sent = [h for h in sent if front.known(h)]
    assert len(sent) == len(front.FLOOR_MODES) * (cpm.MAX_DATA + 1) * 2 + 2 * (len(front.CONNECT_GRIDS) << cpm.CONNECT_HASH_BITS) + 2 * len(front.CALL_SYMS)
    for i, h in enumerate(sent[::17]):
        got, score, lead = front.read_floor_head(_head(h, 0.0, i), LEAD, None, 0.0)
        assert got == h and score > 2 * front.FLOOR_LLR and lead > 2 * front.FLOOR_MARGIN
    noise = np.random.default_rng(1).normal(size=60 * FS)
    T = front.FLOOR_GRID.T
    top = max(front.read_floor_head(noise, s, None, 0.0)[1] for s in range(0, len(noise) - front.floor_head_samples(), 4 * T))
    assert top < front.PRIME_THR < front.FLOOR_LLR


def test_a_front_whose_header_faded_locks_nothing():
    """#518: the front alone clears the score gate, and any of the 4096 words wins: 4% of them one this version sends,
    a burst of up to 115 s. Its own copy, a dup burst's mid front, both, and in an expected reply's window."""
    g = front.FLOOR_GRID
    over = primed = 0
    for seed in range(150):
        x = np.zeros(LEAD + 5 * FS)
        for at, pat, when in ((LEAD, front.FLOOR, seed % 3 != 1), (LEAD + front.FLOOR_MID_AT, front.FLOOR_MID, seed % 3 != 0)):
            if when:
                a = front.tones_audio(g, pat, 1.0)
                x[at:at + len(a)] = a
        y = hfchannel.awgn(x, 0.0, seed=seed, s_power=1.0)
        for k in front.scan(y, 0, LEAD + 3 * FS):
            if k.kind in ("floor", "mid"):
                assert front.floor_lock(y, k) is None
                over += front.floor_lock(y, k, margin=0.0) is not None
        if seed % 3 == 0:
            assert front.prime_lock(y, LEAD - 400, LEAD + 400, 0.0) is None
            primed += front.prime_score(y, LEAD - 400, LEAD + 400, 0.0)[0] > front.PRIME_THR
    assert over >= 5 and primed  # (they do lock, but for the margin)


@pytest.mark.parametrize("h", [front.FloorHeader(14, 2, False), front.FloorHeader(12, 8, True), front.FloorHeader(2, 12, False),
                               front.FloorHeader(1, 3, True, version=1), front.FloorHeader(1, 3, False, reserved=1)])
def test_a_newer_stations_header_locks_nothing(h):
    """Read strong and weak: it must not be taken for the known header nearest it."""
    assert not front.known(h)
    for snr in (10.0, -8.0, -12.0):
        for seed in range(4):
            y = _head(h, snr, seed)
            hits = [k for k in front.scan(y) if k.kind in ("floor", "mid")]
            assert hits and all(front.floor_lock(y, k) is None for k in hits)


def test_a_weak_head_locks_below_the_old_front_gate():
    """At -16 dB some heads' fronts fall short of the gate they once had to clear alone (share 0.092, LLR 10), and
    the head read whole finds them."""
    h = front.FloorHeader(1, 0, False)
    won = 0
    for seed in range(60):
        y = _head(h, -16.0, seed)
        for k in front.scan(y, 0, LEAD + FS):
            lock = front.floor_lock(y, k) if k.kind == "floor" else None
            if lock is not None:
                assert abs(lock["head"] - LEAD) <= front.FLOOR_GRID.T // 4 and lock["n_data"] == 0
                won += k.score <= 0.092 or k.lam <= 10.0
    assert won >= 3


@pytest.mark.python_only("it spies on front.floor_lock, which the C++ receiver never calls")
def test_a_stream_reads_a_waiting_front_only_when_there_is_more_to_read(monkeypatch):
    """A front on noise: its own copy once, then both once the second could be in, not on every feed between."""
    calls = []
    lock = front.floor_lock
    monkeypatch.setattr(front, "floor_lock", lambda x, hit, *a: calls.append(hit) or lock(x, hit, *a))
    x = front.tones_audio(front.FLOOR_GRID, front.FLOOR, 1.0)  # no header after it
    y = np.concatenate([np.zeros(FS), x, np.zeros(6 * FS)])
    y = hfchannel.awgn(y, -3.0, seed=5, s_power=1.0)
    rx = receiver.Receiver(modem.Accept.of(), cpm_grids=tuple(cpm.GRIDS))
    for i in range(0, len(y), 160):
        assert not [k for k, _ in rx.feed(y[i:i + 160]) if k == "burst"]
    ours = [h for h in calls if h.kind == "floor" and h.lam > 20]
    assert [h.tried for h in ours] == [False, True]


def test_floor_copy_rows_fit_every_grid():
    for grid in cpm.GRIDS:
        first, k = front.floor_copy_rows(grid)
        g = cpm.GRIDS[grid]
        assert front.floor_head_samples() + first * g.T == front.FLOOR_MID_AT
        assert k * g.T == front.floor_head_samples()


@pytest.mark.parametrize("i", range(len(front.FAMILY)))
def test_scan_finds_and_names_each_family_front(i):
    y = _air(front.tones_audio(front.OFDM_GRID, front.FAMILY[i], 1.0), 0.0, 37.0, i)
    hits = [h for h in front.scan(y) if h.kind == "ofdm"]
    best = max(hits, key=lambda h: h.score)
    assert best.index == i and abs(best.start - LEAD) <= front.OFDM_GRID.T // 4 and abs(best.cfo - 37.0) < 10


def test_scan_on_noise_is_quiet():
    hits = front.scan(np.random.default_rng(2).normal(size=120 * FS))
    assert sum(h.kind == "ofdm" for h in hits) <= 4  # 8 templates at 0.0026 reads/s each: 2.5 expected in 120 s
    assert sum(h.kind != "ofdm" for h in hits) <= 60  # 0.23/s: 28 expected


@pytest.mark.parametrize("mode", ["ack-1f", "n10-ack-4f", "n4-ack-2f", "qpsk-r1/2"])
def test_ofdm_burst_round_trips_behind_its_front(mode):
    spec = SUBMODES[mode]
    rng = np.random.default_rng(3)
    pl = [rng.bytes(codes.payload_bytes(spec))]
    x = modem.modulate(pl, spec)
    assert len(x) == round(modem.burst_seconds(spec, 1) * FS)
    b = modem.decode_received(receiver.receive_any(_air(x, 5.0, 31.0, 4), lead=FS))
    assert b.submode == spec and b.crc_ok == [True] and b.payloads == pl


@pytest.mark.parametrize("mode", ["fsk16r25-r1/2", "fsk8r50-r1/3", "fsk32r62-r1/2", "fsk8w50-r1/2"])
@pytest.mark.parametrize("dup", [False, True])
def test_floor_burst_round_trips_behind_the_head(mode, dup):
    spec = cpm.SPECS[mode]
    ctl = cpm.CTL[spec.grid]
    pl = np.random.default_rng(5).bytes(codes.payload_bytes(ctl))
    x = cpm.modulate(spec, [codes.encode(ctl, pl)] * (1 + dup), dup)
    assert abs(len(x) / FS - cpm.burst_seconds(spec, 1 + dup, dup)) <= 2 * cpm.RAMP_S + 1e-9
    r = receiver.receive_any(_air(x, 0.0, -27.0, 6), lead=FS)
    assert r is not None and r["spec"] == spec and r["dup"] == dup
    assert codes.decode(ctl, r["soft"][0]) == (pl, True)


@pytest.mark.parametrize("dup, connect_hash", [(False, None), (True, None), (False, 5)])
def test_known_rows_are_the_tones_sent(dup, connect_hash):
    spec, g = cpm.SPECS["fsk16r25-r1/2"], cpm.GRIDS["c16r25"]
    ctl = cpm.CTL[spec.grid]
    pl = np.random.default_rng(5).bytes(codes.payload_bytes(ctl))
    x = cpm.modulate(spec, [codes.encode(ctl, pl)] * (1 + dup), dup, connect_hash=connect_hash)
    s0 = front.floor_head_samples()
    head = cpm.head_rows(g, s0)
    rows, tones = cpm.known_rows(g, spec, 0, dup, connect_hash, head)
    assert head == 40 and len(rows) == head * (1 + dup)
    n = cpm.layout(g.name, cpm.stream_symbols(g.name, 0, dup)).n
    E = np.abs(cpm.bins(g, x, 0, head + n, 0.0)) ** 2
    np.testing.assert_array_equal(E[rows + head].argmax(axis=1), tones)
    assert cpm.head_rows(g, s0 - 1) == 0  # not whole in the audio
    assert cpm.head_rows(cpm.GRIDS["c8r50"], s0) == 0  # another grid's symbols


def test_the_head_steadies_the_control_behind_it():
    """#597: the control's coherent metric with the head's known rows favours the tones sent by more than without
    them, on AWGN near the control's floor."""
    spec, g = cpm.SPECS["fsk16r25-r1/2"], cpm.GRIDS["c16r25"]
    ctl, gain = cpm.CTL[spec.grid], []
    for seed in range(6):
        coded = codes.encode(ctl, np.random.default_rng(seed).bytes(codes.payload_bytes(ctl)))
        y = _air(cpm.modulate(spec, [coded], False), -13.5, 11.0, seed)
        r = cpm.receive(y, dict(band=g.name, spec=spec, n_data=0, dup=False, start=LEAD + front.floor_head_samples(), cfo=11.0))
        sent = cpm.to_tones(g, coded)
        mean = lambda M: float(np.mean(M[np.arange(len(sent)), sent] - np.logaddexp.reduce(M, axis=1)))  # noqa: E731
        gain.append(mean(cpm.dd_metric(r, {}, 0)) - mean(cpm.dd_metric({k: v for k, v in r.items() if k != "Z_head"}, {}, 0)))
    assert np.mean(gain) > 0.05 and min(gain) > -0.05, gain


def test_dup_burst_locks_from_its_mid_front_when_the_head_is_lost():
    spec = cpm.SPECS["fsk16r25-r1/2"]
    ctl = cpm.CTL[spec.grid]
    pl = np.random.default_rng(7).bytes(codes.payload_bytes(ctl))
    x = cpm.modulate(spec, [codes.encode(ctl, pl)] * 2, True)
    x[:front.floor_head_samples()] = 0.0  # the head faded out
    y = _air(x, 5.0, 12.0, 8)
    hits = front.scan(y)
    assert not any(h.kind == "floor" for h in hits)
    mid = next(h for h in hits if h.kind == "mid")
    lock = front.floor_lock(y, mid)
    assert lock is not None and lock["dup"] and abs(lock["start"] - LEAD - front.floor_head_samples()) <= 16


def test_dup_burst_whose_first_header_copy_is_lost_reads_both():
    """A FLOOR hit whose copy-1 header fails its CRC reads copies 1 and 2 combined: the lock says so (copies 2,
    header_end after copy 2), as a mid hit's does."""
    spec = cpm.SPECS["fsk16r25-r1/2"]
    ctl = cpm.CTL[spec.grid]
    pl = np.random.default_rng(7).bytes(codes.payload_bytes(ctl))
    x = cpm.modulate(spec, [codes.encode(ctl, pl)] * 2, True)
    T = front.FLOOR_GRID.T
    hdr = len(front.FLOOR) * T  # copy 1's header after the head's front: faded out
    x[hdr:hdr + front.FLOOR_HDR_SYMS * T] = 0.0
    y = _air(x, 5.0, 12.0, 8)
    hit = next(h for h in front.scan(y) if h.kind == "floor")
    lock = front.floor_lock(y, hit)
    c2_end = hit.start + front.FLOOR_MID_AT + (len(front.FLOOR) + front.FLOOR_HDR_SYMS) * T
    assert lock is not None and lock["dup"] and lock["copies"] == 2
    assert abs(lock["header_end"] - c2_end) <= T and lock["header_end"] > lock["start"]


def test_connect_header_carries_grid_and_hash():
    for grid, name in cpm.CONNECT_HEADER.items():
        spec = cpm.SPECS[name]
        h = front.floor_header_for(spec, 0, False, connect_hash=5)
        g = front.FLOOR_GRID
        y = _air(front.tones_audio(g, front.floor_head_symbols(h), 1.0), 10.0, 0.0, 9)
        lock = front.floor_lock(y, next(k for k in front.scan(y) if k.kind == "floor"))
        assert lock["spec"] == spec and lock["connect_hash"] == 5 and lock["n_data"] == 0


def test_reserved_front_reads_no_burst():
    y = _air(front.tones_audio(front.OFDM_GRID, front.FAMILY[5], 1.0), 10.0, 0.0, 10)
    hits = front.scan(y)
    assert any(h.index == 5 and h.band is None for h in hits)
    assert receiver.receive_any(y, lead=FS) is None


def test_streaming_receiver_hears_every_kind_of_burst():
    rng = np.random.default_rng(11)
    parts, sent = [np.zeros(FS)], []
    for mode in ("ack-1f", "n4-ack-2f"):
        spec = SUBMODES[mode]
        parts += [modem.modulate([rng.bytes(codes.payload_bytes(spec))], spec), np.zeros(FS)]
        sent.append(mode)
    for mode, dup in (("fsk16r25-r1/2", False), ("fsk8w50-r1/2", True)):
        spec = cpm.SPECS[mode]
        ctl = cpm.CTL[spec.grid]
        coded = codes.encode(ctl, rng.bytes(codes.payload_bytes(ctl)))
        parts += [cpm.modulate(spec, [coded] * (1 + dup), dup), np.zeros(FS)]
        sent.append(mode)
    y = hfchannel.apply_channel(np.concatenate(parts), snr_db=0.0, freq_offset_hz=17.0, seed=12)
    rx = receiver.Receiver(modem.Accept.of(), cpm_grids=tuple(cpm.GRIDS))
    got = [d for i in range(0, len(y), 160) for k, d in rx.feed(y[i:i + 160]) if k == "burst"]
    assert [d["header"]["spec"].name for d in got] == sent and all(d["rx"] is not None for d in got)


def test_prime_lock_reads_a_head_in_its_window_and_not_noise():
    spec = cpm.SPECS["fsk8w50-r1/2"]
    ctl = cpm.CTL[spec.grid]
    x = cpm.modulate(spec, [codes.encode(ctl, bytes(codes.payload_bytes(ctl)))], False)
    y = _air(x, 0.0, 9.0, 13)
    lock = front.prime_lock(y, LEAD - 400, LEAD + 400, 8.0)
    assert lock is not None and lock["primed"] and lock["spec"] == spec and abs(lock["head"] - LEAD) <= 16
    noise = np.random.default_rng(14).normal(size=4 * FS)
    assert front.prime_lock(noise, LEAD - 1200, LEAD + 1200, 0.0) is None


def test_floor_lock_of_a_head_starting_before_the_buffer_is_none():
    h = front.FloorHeader(1, 0, False)
    x = front.tones_audio(front.FLOOR_GRID, front.floor_head_symbols(h), 1.0)[40:]
    hit = front.Hit("floor", 0, -40, 0.0, 0.5, 30.0)
    assert front.floor_lock(x, hit) is None


def test_nofront_cap_and_frontless_tx():
    import random

    from data2g.arq import frames as F
    from data2g.arq import phy as PHY
    from data2g.arq import session as S
    from data2g.arq.burst import Slot, TxBurst, ctl_mask
    from data2g.arq.policy import GearShifter

    s = S.Session("W1AW", GearShifter(), rng=random.Random(1))
    assert s.local_caps() & F.CAP_NOFRONT
    s.nofront = False  # a CPU-constrained station: the front's detector only
    assert not s.local_caps() & F.CAP_NOFRONT
    pl = bytes(codes.payload_bytes(SUBMODES["ack-1f"]))
    with_f = PHY.tx_audio(TxBurst("ack-1f", [Slot(ctl_mask(0, 0, 5), 0, pl)], 0, 2))
    bare = PHY.tx_audio(TxBurst("ack-1f", [Slot(ctl_mask(0, 0, 5), 0, pl)], 0, 2, front=False))
    assert len(with_f) - len(bare) == front.ofdm_samples()


def test_band_search_finds_a_frontless_ofdm_burst():
    spec = SUBMODES["n10-ack-4f"]
    pl = [np.random.default_rng(15).bytes(codes.payload_bytes(spec))]
    bare = modem.modulate_bits(codes.spread(np.stack([codes.encode(spec, pl[0], index=0)]), spec.bits_per_cu,
                                              nc=codes.spread_cells(spec)), spec)
    y = _air(bare, 5.0, 11.0, 16)
    assert receiver.receive_any(y, lead=FS) is None
    b = modem.decode_received(receiver.receive_any(y, lead=FS, band_search=True))
    assert b.crc_ok == [True] and b.payloads == pl


def test_c32r62_opens_with_its_light_front_and_keeps_its_own_copies():
    spec = cpm.SPECS["fsk32r62-r1/2"]
    ctl = cpm.CTL[spec.grid]
    pl = np.random.default_rng(17).bytes(codes.payload_bytes(ctl))
    x = cpm.modulate(spec, [codes.encode(ctl, pl)], False)
    lay = cpm.layout(spec.grid, cpm.stream_symbols(spec.grid, 0, False))
    assert lay.front == 0 and len(lay.hdr_rows[0]) and len(lay.sync_rows)  # its own copies and mid block stay
    hit = next(h for h in front.scan(_air(x, 0.0, 5.0, 18)) if h.kind == "ofdm")
    assert hit.light == "c32r62" and abs(hit.start - LEAD) <= front.OFDM_GRID.T // 4


@pytest.mark.parametrize("dup", [False, True])
def test_c32r62_locks_from_its_mid_block_when_its_front_faded(dup):
    """#598: offline and streamed, the lock is the burst's own start and its transmission's head."""
    spec = cpm.SPECS["fsk32r62-r1/2"]
    ctl = cpm.CTL[spec.grid]
    rng = np.random.default_rng(19)
    pl, data = rng.bytes(codes.payload_bytes(ctl)), rng.bytes(codes.payload_bytes(spec))
    x = cpm.modulate(spec, [codes.encode(ctl, pl)] * (1 + dup) + [codes.encode(spec, data)], dup)
    x[:front.ofdm_samples()] = 0.0
    y = _air(x, 0.0, 21.0, 20)
    assert not any(h.light for h in front.scan(y))
    r = receiver.receive_any(y, lead=FS)
    assert r is not None and r["spec"] == spec and codes.decode(ctl, r["soft"][0]) == (pl, True)
    rx = receiver.Receiver(modem.Accept.of(), cpm_grids=tuple(cpm.GRIDS))
    got = [e for i in range(0, len(y), 160) for e in rx.feed(y[i:i + 160])]
    assert [k for k, _ in got] == ["header", "burst"]
    h = got[0][1]
    assert h["spec"] == spec and h["dup"] == dup and abs(h["start"] - LEAD - front.ofdm_samples()) <= cpm.GRIDS["c32r62"].T // 4
    assert h["head"] == h["start"] - front.ofdm_samples()
    assert codes.decode(ctl, got[1][1]["rx"]["soft"][0]) == (pl, True)


@pytest.mark.python_only("it counts cpm.find_mid's calls, which the C++ receiver never makes")
def test_steady_noise_runs_no_mid_block_search(monkeypatch):
    calls = []
    monkeypatch.setattr(cpm, "find_mid", lambda *a, **k: calls.append(1))
    rx = receiver.Receiver(modem.Accept.of(), cpm_grids=tuple(cpm.GRIDS), blank=False)
    rng = np.random.default_rng(21)
    for i in range(20 * 8):  # 20 s: the sense gate's floor needs 5
        if i == 10 * 8:
            assert calls  # (open until it has one)
            calls.clear()
        rx.feed(rng.normal(0, 0.1, FS // 8))
    assert not calls


def test_a_nofront_link_times_its_ofdm_bursts_without_the_front():
    """GearShifter.front (off once the peer advertised CAP_NOFRONT): my OFDM bursts' airtime and SIZE_S fit
    lose the front's 0.32 s; a CPM burst keeps its head either way."""
    from data2g.arq.policy import SIZE_S, GearShifter, slots_for
    from data2g.arq.modes import MODES

    g = GearShifter()
    with_f = g.airtime("qpsk-r1/3", 10), g.airtime("fsk16r25-r1/2", 3)
    g.front = False
    assert with_f[0] - g.airtime("qpsk-r1/3", 10) == pytest.approx(front.ofdm_samples() / FS)
    assert g.airtime("fsk16r25-r1/2", 3) == with_f[1]
    assert slots_for(MODES["qpsk-r1/3"], SIZE_S[3], front=False) == slots_for(MODES["qpsk-r1/3"], SIZE_S[3]) + 1


@pytest.mark.parametrize("kind, past", [("ofdm", (-160, 200, 8)), ("floor", (-320, 400, 40)), ("narrow", (-320, 400, 40))])
def test_two_scans_report_a_front_between_them_once(kind, past):
    """A stream scans in steps. The one that ended on a front's rising edge reported it there too, up to 52 samples early
    and 6 Hz off, and the burst's lock was tried on that first."""
    g = front.OFDM_GRID if kind == "ofdm" else front.FLOOR_GRID
    pat = {"ofdm": front.FAMILY[1], "floor": front.FLOOR, "narrow": front.NARROW}[kind]
    head = front.FloorHeader(9, 11, True, reserved=1)
    x = front.narrow_head_audio(head, 1.0) if kind == "narrow" else front.tones_audio(g, pat, 1.0)
    end, narrow = 4000, kind == "narrow"
    for d in range(*past):
        y = np.concatenate([np.zeros(end + d), x / np.max(np.abs(x)), np.zeros(FS)])
        y += np.random.default_rng(1000 + d).normal(scale=0.05, size=len(y))
        hits = [h for lo, hi in ((0, end), (end, end + 2000)) for h in front.scan(y, lo, hi, narrow=narrow)]
        hits = [h for h in hits if h.kind == kind and h.index == (kind == "ofdm")]
        assert len(hits) == 1, (d, hits)
        off = front.NARROW_OFFSET_HZ if narrow else 0.0
        assert abs(hits[0].start - end - d) <= g.T // 8 and abs(hits[0].cfo - off) <= g.rate / 8


def test_a_streams_step_that_ends_on_the_front_loses_nothing():
    """One header and one burst, wherever the burst starts in the receiver's steps: at 584 and 592 a first lock used to fail."""
    x = modem.modulate([bytes(codes.payload_bytes(SUBMODES["w48-16qam-r1/2"]))] * 2, "w48-16qam-r1/2")
    x = x / np.max(np.abs(x))
    for off in (568, 584, 592, 600, 1100):
        y = np.concatenate([np.zeros(FS + off), x, np.zeros(FS // 2)])
        y += np.random.default_rng(off).normal(scale=0.02, size=len(y))
        rx = receiver.Receiver(modem.Accept.of())
        events = [e for at in range(0, len(y), 1000) for e in rx.feed(y[at : at + 1000])]
        assert [k for k, _ in events] == ["header", "burst"] and events[1][1]["rx"] is not None, off
