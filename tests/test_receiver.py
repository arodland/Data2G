"""The streaming receiver (data2g.receiver) without audio hardware: a
burst through the 48 kHz audio path, false locks, BUSY, the header-copy
path, and what Accept lets through."""

import numpy as np
import pytest
from scipy import signal as sps

from data2g import audio, codes, hfchannel, modem, receiver
from data2g.config import ACQUIRE_REACH_HZ, FS, SUBMODES

# 37 Hz on HF; inside FM's +-12.5 Hz search there (FM audio has no offset)
CFO_HZ = min(37.0, 0.8 * ACQUIRE_REACH_HZ)
from data2g.kisslink import pack_frames, unpack_frames


def test_a_burst_decodes_while_it_arrives(monkeypatch, request):
    """config.SPREAD_WINDOW: the receiver reports codeword groups as they
    complete ("partial"), a ModemRx decodes them before the burst ends, and
    the "burst" event finishes it: every slot as the whole-burst decode."""
    from data2g import config
    from data2g.arq import phy as PHY

    if SUBMODES["w48-16qam-r1/2"].band in config.SC_BANDS:
        pytest.skip("partial decode (DECODE_EARLY) is FM whole-pilot-row only; scattered pilots wait for the closing pilot")
    if request.config.getoption("--native") and not (config.DECODE_EARLY and config.SPREAD_WINDOW):
        pytest.skip("native's windows are compiled in: FM's (config.SPREAD_WINDOW)")

    for mod in (config, receiver):
        monkeypatch.setattr(mod, "SPREAD_WINDOW", 8)
    monkeypatch.setattr(config, "EST_WINDOW", 8)
    monkeypatch.setattr(receiver, "DECODE_EARLY", True)
    spec = SUBMODES["w48-16qam-r1/2"]
    rng = np.random.default_rng(6)
    sent = [rng.bytes(codes.payload_bytes(spec)) for _ in range(7)]  # 28 frames
    x = np.concatenate([np.zeros(FS), modem.modulate(sent, spec), np.zeros(FS)])
    y = hfchannel.apply_channel(x, snr_db=22, seed=2)
    rx, inc, early = receiver.Receiver(modem.Accept.of([spec.name])), None, []
    done = None
    for i in range(0, len(y), FS // 4):
        for kind, ev in rx.feed(y[i:i + FS // 4]):
            if kind == "partial":
                inc = inc or PHY.ModemRx(ev["rx"], {}, None)
                early += inc.advance(ev["rx"])
            elif kind == "burst":
                inc.advance(ev["rx"])
                done = inc
    assert len(early) >= 4 and done is not None
    got = [done.decode(s, (0, 0, 0), 0, None) for s in range(7)]
    assert got == sent


def test_burst_through_the_audio_path_and_streaming_receiver():
    spec = SUBMODES["qpsk-r1/5"]
    packets = [b"CQ CQ de TEST" * 3, bytes(range(200))[:90]]
    x = modem.modulate(pack_frames(packets, codes.payload_bytes(spec)), spec)
    x = np.concatenate([np.zeros(FS), x, np.zeros(FS)])
    y = hfchannel.apply_channel(x, snr_db=15, freq_offset_hz=20.0, ppm=5, seed=1)
    card = sps.resample_poly(y, 48000 // FS, 1)  # as the TNC's 48 kHz device would carry it
    dec, rx, got = audio.Decimator(48000), receiver.Receiver(modem.Accept.of(["qpsk-r1/5"], min_score=0.35)), []
    for i in range(0, len(card), 24000):  # half-second chunks
        for kind, ev in rx.feed(dec(card[i : i + 24000])):
            if kind == "burst":
                b = modem.decode_received(ev["rx"])
                got += [f for f, _ in unpack_frames(b.payloads, b.crc_ok)[0]]
    assert got == packets


def test_digital_silence_is_not_searched():
    rx = receiver.Receiver(modem.Accept.of(["qpsk-r1/5"]))
    assert rx.feed(np.zeros(5 * FS)) == [] and not rx.busy


def test_accept_caps_codewords_by_burst_length():
    a = modem.Accept.of(["qpsk-r1/5", "w48-qpsk-r1/2"], max_secs=10)
    lim = dict(a.max_cw)
    # qpsk-r1/5: 8 frames (1.15 s at HF's numerology) a codeword after ~0.4 s
    # of preamble and header: the most whose burst fits 10 s (8 on HF). The cap is on the header's claim: the
    # burst behind its universal front (data2g.front), which a burst planned with the front within it
    from data2g import front

    spec = SUBMODES["qpsk-r1/5"]
    fits = max(n for n in range(1, 64) if modem.burst_seconds(spec, n) - front.ENABLED * front.ofdm_samples() / FS <= 10)
    assert lim["qpsk-r1/5"] == fits and (FS != 8000 or fits == 8) and a.bands == ["w", "w48"]
    assert "qpsk-r1/5" not in dict(modem.Accept.of(["qpsk-r1/5"], max_secs=1).max_cw)


def test_rx_rejects_headers_outside_accept():
    spec = SUBMODES["qpsk-r1/5"]
    rng = np.random.default_rng(0)
    x = modem.modulate([rng.bytes(codes.payload_bytes(spec)) for _ in range(6)], spec)
    x = np.concatenate([np.zeros(FS), x, np.zeros(FS)])
    assert modem.find_burst(x, accept=modem.Accept.of(["qpsk-r1/5"]))["n_cw"] == 6
    for accept in (modem.Accept.of(["qpsk-r1/5"], max_secs=5, min_score=0.35),  # claims 7 s
                   modem.Accept.of(["qpsk-r1/3"], min_score=0.35)):  # another submode
        try:
            modem.find_burst(x, accept=accept)
            raise AssertionError(f"accepted under {accept}")
        except modem.SyncError:
            pass


def _whole_buffer_search(monkeypatch):
    """The receiver's old search (every start of the buffer, the buffer's
    own noise level). The incremental search takes its noise level from the
    recent audio, so data whose preamble was lost no longer false-locks;
    these tests need a false lock to test what follows one."""
    monkeypatch.setattr(receiver.Receiver, "_stats", lambda self, w0=0: None)
    monkeypatch.setattr(receiver.Receiver, "_searched", lambda self: None)


def test_a_false_lock_on_data_does_not_cost_the_next_burst(monkeypatch):
    """Data whose preamble was lost can read as a burst with a random header
    (w floor 0.25: about half the time), claiming up to a long burst's
    length. A real burst arriving meanwhile must still be received: the
    receiver keeps searching and a better header supersedes."""
    from data2g.config import BANDS, LEADIN_SAMPLES

    monkeypatch.setitem(modem.HEADER_MIN_SCORE, "w", 0.25)  # 0.33 now rejects the false locks this needs
    _whole_buffer_search(monkeypatch)
    spec = SUBMODES["qpsk-r1/2"]
    from data2g import front

    cut = front.ofdm_lead() + LEADIN_SAMPLES + BANDS[spec.sync_band].preamble_samples + modem.header_samples(spec.sync_band)
    got_any = 0
    for seed in range(4):
        rng = np.random.default_rng(seed)
        pl = [bytes(rng.integers(0, 256, codes.payload_bytes(spec), dtype=np.uint8)) for _ in range(8)]
        real = [bytes(rng.integers(0, 256, codes.payload_bytes(spec), dtype=np.uint8)) for _ in range(2)]
        x = np.concatenate([np.zeros(FS), modem.modulate(pl, spec)[cut:], np.zeros(FS // 4),
                            modem.modulate(real, spec), np.zeros(2 * FS)])
        y = hfchannel.awgn(x, 12, seed=seed, s_power=1.0)
        rx = receiver.Receiver(modem.Accept.of(None, 16.0))
        rx.band_search = True  # (under the universal front: a CAP_NOFRONT session's search, which can false-lock)
        bursts = [ev for i in range(0, len(y), FS // 10) for k, ev in rx.feed(y[i:i + FS // 10]) if k == "burst"]
        ok = [modem.decode_received(b["rx"]).payloads == real for b in bursts if b["rx"] is not None]
        assert any(ok), (seed, [(b["header"]["spec"].name, b["header"]["score"]) for b in bursts])
        got_any += len(bursts) > 1
    assert got_any  # at least one seed actually false-locked first (the case under test)


def test_a_half_arrived_header_is_waited_for_not_misread():
    """A search landing while a real burst's header is still arriving must
    wait for it: reading the shifted positions that fit read garbage (score
    ~0.25, a random submode and length) that passed the w floor and hid the
    real header (the audio loopback missed replies this way)."""
    for seed in range(24):
        # w, and n10 whose longer header let the w detector's shorter one
        # (read off the same narrow preamble) commit first (a CQ frame at 500)
        spec = SUBMODES["ack-1f" if seed < 12 else "n10-qpsk-r1/3"]
        rng = np.random.default_rng(seed)
        pl = [bytes(rng.integers(0, 256, codes.payload_bytes(spec), dtype=np.uint8)) for _ in range(2)]
        lead = int(rng.uniform(1.6, 2.2) * FS)  # the receiver's first search at 1.6 s + k * 0.5 s
        x = np.concatenate([np.zeros(lead), modem.modulate(pl, spec), np.zeros(2 * FS)])
        # near-digital silence around it, as a sound-card loopback (or a
        # muted receiver) gives: the case the loopback hit
        y = x + np.random.default_rng(seed).normal(0, 1e-6, len(x)) if seed % 2 else hfchannel.awgn(x, 20, seed=seed,
                                                                                                    s_power=1.0)
        rx = receiver.Receiver(modem.Accept.of(None, 16.0))
        events = [(k, ev) for i in range(0, len(y), FS // 10) for k, ev in rx.feed(y[i:i + FS // 10])]
        heads = [ev for k, ev in events if k == "header"]
        assert heads and all(h["spec"].name == spec.name and h["score"] > 0.9 for h in heads), (
            seed, [(h["spec"].name, round(h["score"], 2)) for h in heads])


@pytest.mark.hf_only("MPD narrow-band streaming regression (issue #383): HF submodes and 8 kHz channel")
def test_later_data_peaks_do_not_starve_a_valid_narrow_header():
    """Issue #383: on MPD, a valid n10/n4 header scoring under STREAM_COMMIT_SCORE
    must not be held back as 'still arriving' by later peaks on its own data
    symbols until Receiver._searched() masks its preamble out."""
    from data2g import front
    from data2g.arq.engine import receive_accept
    from data2g.arq.policy import slots_for

    blk = FS // 50
    for name, snr, seed in (("n10-ack-4f", 0, 375004), ("n4-ack-2f", 2, 375007)):
        spec = SUBMODES[name]
        rng = np.random.default_rng(seed)
        pls = [rng.bytes(codes.payload_bytes(spec)) for _ in range(min(4, slots_for(spec, 6.0)))]
        x = modem.modulate(pls, spec)[front.ofdm_samples():]
        lead = FS + int(rng.integers(0, FS // 2))
        y = np.concatenate([np.zeros(lead), x, np.zeros(2 * FS)])
        y = hfchannel.freq_shift(hfchannel.sample_clock_offset(y, 10), float(rng.uniform(-40, 40)))
        y = hfchannel.fading(y, "mpd", seed=seed)
        y = hfchannel.awgn(y, snr, seed=seed + 1, s_power=hfchannel.active_power(x))

        rx = receiver.Receiver(receive_accept(), (), True)
        rx.band_search = True
        bursts = [d for i in range(0, len(y) - blk + 1, blk) for k, d in rx.feed(y[i:i + blk]) if k == "burst"]
        good = [b for b in bursts if b["rx"] is not None and b["header"]["spec"].name == name]
        assert good, (name, seed, [(b["header"]["spec"].name, round(b["header"]["score"], 3)) for b in bursts])
        dec = modem.decode_received(good[0]["rx"])
        assert dec.crc_ok[0] and dec.payloads[0] == pls[0]


@pytest.mark.hf_only("its false headers are a seed-picked chance under HF's CRC seed and 8 kHz samples; "
                     "FM's seed meets none, so the run-on it guards never starts")
def test_busy_ends_with_the_signal_not_a_false_headers_claim(monkeypatch):
    """A burst whose preamble was missed reads as false headers claiming up
    to 15 s past where the audio ends. BUSY (Receiver.channel_busy, what the
    host reports) follows the pilots and the in-band energy, so it ends with
    the signal. The internal hold (Receiver.busy, what holds this station's
    replies) ran on for the claim; now a suspect lock whose pilots never came
    is let go after Receiver.RELEASE_S of them measurably absent, and the hold
    ends too (RELEASE_S = 0: the old run-on). (The w header floor, 0.33, now
    rejects these false headers; at 0.25 they got through, which this
    reproduces to test BUSY on its own.)"""
    import sys
    from pathlib import Path

    import numpy as np

    from data2g import hfchannel, modem
    from data2g.arq import phy as PHY
    from data2g.arq.engine import Engine
    from data2g.config import BANDS, FS
    from data2g.receiver import Receiver

    sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
    import outcome_data as O

    monkeypatch.setitem(modem.HEADER_MIN_SCORE, "w", 0.25)
    _whole_buffer_search(monkeypatch)
    rng = np.random.default_rng(2)  # (a draw whose cut reads as a false header behind the universal front)
    x = PHY.tx_audio(O.burst("qpsk-r1/2", 20, rng))
    from data2g import front

    lead = front.ofdm_samples() * front.ENABLED  # (the universal front ahead of the lead-in)
    cut = x[lead + BANDS["w"].preamble_samples + modem.header_samples("w") + 800 + int(rng.integers(0, 3000)):]
    y = np.concatenate([np.zeros(FS * 20), cut, np.zeros(FS * 12)])
    y = hfchannel.awgn(y, 20.0, seed=1, s_power=hfchannel.active_power(x))
    end = FS * 20 + len(cut)
    release_s = Receiver.RELEASE_S  # the shipped value, before after() patches it

    def after(release_s):
        monkeypatch.setattr(Receiver, "RELEASE_S", release_s)
        r = Receiver(Engine("W1AW", seed=1).accept)
        r.band_search = True  # (under the universal front: a CAP_NOFRONT session's search, which can false-lock)
        busy_after = held_after = 0.0
        for i in range(0, len(y), FS // 50):
            r.feed(y[i:i + FS // 50])
            if i >= end:
                busy_after += r.channel_busy / 50
                held_after += r.busy / 50
        return busy_after, held_after

    busy_after, held_after = after(0.0)
    assert busy_after <= 1.0 and held_after > 4.0, (busy_after, held_after)  # 11.6 s
    busy_after, held_after = after(release_s)  # RELEASE_S dark in a row
    assert busy_after <= 1.0 and held_after <= release_s + 1.0, (busy_after, held_after)


def _false_lock_clip(starts):
    """On air (recordings/20261024-190009, t 1652.0): a false n4-qpsk-r1/5
    header (score 0.33) claimed 52 s, and the FSK bursts inside it were never
    searched for. Whether a false header is met depends on where the searches
    fall (each hop, 0.26 s here, and the search span): the clip from each of
    `starts` (samples). -> how many met a suspect header first."""
    from pathlib import Path

    from data2g import cpm
    from data2g.arq.engine import Engine

    y = np.load(Path(__file__).parent / "data" / "kc2g_n4_false_lock_fsk.npz")["audio"].astype(np.float64)
    blk, false_locks = FS // 50, 0
    for o in starts:
        rx = receiver.Receiver(Engine("KC2G", seed=1).accept, cpm_grids=tuple(cpm.GRIDS))
        evs = [ev for i in range(o, len(y), blk) for ev in rx.feed(y[i:i + blk])]
        heads = [(ev["spec"].name, ev["score"]) for kind, ev in evs if kind == "header"]
        false_locks += heads[0][0] != "fsk16r25-r1/2" and heads[0][1] < receiver.Receiver.SUSPECT_SCORE
        got = [ev for kind, ev in evs if kind == "burst" and ev["rx"] is not None]
        assert [ev["header"]["spec"].name for ev in got] == ["fsk16r25-r1/2"], (o, heads)
    return false_locks


@pytest.mark.own_sync("a protocol-12 recording: its CPM bursts carry no universal front")
@pytest.mark.hf_only("an 8 kHz HF recording, HF protocol headers")
def test_a_cpm_burst_replaces_a_suspect_header_claiming_its_span(protocol):
    """A CPM lock replaces a suspect header while it is pending, and a CPM
    front waiting for its second header copy survives the suspect burst's
    trim. At 220 ms: the n4-qpsk-r1/5 header as on air; at 22.5 ms a
    polar-k96-f8 one, under which the FSK front waits (its first header copy
    is weak). The starts move with the search span and the detector's noise
    level (re-pick them from the slow test's sweep)."""
    protocol(12)  # recorded under it
    assert _false_lock_clip([1760, 180]) == 2, "the clip no longer meets its false headers: re-pick the starts"


@pytest.mark.own_sync("a protocol-12 recording: its CPM bursts carry no universal front")
@pytest.mark.slow
@pytest.mark.hf_only("an 8 kHz HF recording, HF protocol headers")
def test_a_cpm_burst_survives_a_suspect_header_at_every_search_phase(protocol):
    protocol(12)
    assert _false_lock_clip(range(0, 13 * 160, 160))


def test_a_burst_whose_head_faded_is_found_from_its_header_copy():
    """Preamble and header lost (a fade): the streaming receiver finds the
    burst from its frame pilots and mid-burst header copy (modem.find_copy)
    and decodes it; noise alone finds nothing."""
    import sys
    from pathlib import Path

    from data2g import cpm, front
    from data2g.arq import phy as PHY
    from data2g.arq.modes import MODES
    from data2g.config import BANDS, LEADIN_SAMPLES

    sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
    import outcome_data as O

    acc = modem.Accept.of(None, 16.0)
    for name, n in (("qpsk-r1/5", 2), ("ack-4f", 1), ("w48-qpsk-r1/2", 3)):
        b = O.burst(name, n, np.random.default_rng(3))
        x = PHY.tx_audio(b)
        sb = MODES[name].sync_band
        head = front.ofdm_samples() * front.ENABLED + LEADIN_SAMPLES + BANDS[sb].preamble_samples + modem.header_samples(sb)
        x = np.concatenate([np.zeros(2 * FS), np.zeros(head), x[head:], np.zeros(2 * FS)])
        y = hfchannel.awgn(hfchannel.freq_shift(x, CFO_HZ), 10, seed=2, s_power=hfchannel.active_power(x))
        rx = receiver.Receiver(acc, cpm_grids=tuple(cpm.GRIDS))
        rx.band_search = True  # (under the universal front the copy lock is a CAP_NOFRONT session's)
        got = [ev for i in range(0, len(y), FS // 10) for k, ev in rx.feed(y[i:i + FS // 10]) if k == "burst"]
        ok = [ev for ev in got if ev["rx"] is not None and ev["rx"]["spec"].name == name
              and all(PHY.ModemRx(ev["rx"], {}).decode(i, s.mask_id, 0, None) == s.payload
                      for i, s in enumerate(b.slots))]
        assert ok and "copy" in ok[0]["header"], (name, [(ev["header"]["spec"].name, "copy" in ev["header"]) for ev in got])
    y = np.random.default_rng(4).normal(size=60 * FS)
    rx = receiver.Receiver(acc, cpm_grids=tuple(cpm.GRIDS))
    assert not [k for i in range(0, len(y), FS // 10) for k, _ in rx.feed(y[i:i + FS // 10])]


@pytest.mark.own_sync("cpm.find / find_mid / late_lock / confirm on the burst's own copies")
def test_a_cpm_burst_whose_first_header_copy_faded_locks_on_both():
    """Front sync clear, first header copy lost (a fade): cpm.find waits for
    the second copy (a candidate before it, a lock from both after), and the
    streaming receiver decodes the burst from that late lock. (Not c8r50:
    with its first copy blanked, a tile alignment two periods early reads
    the front's tiles as a header and early-locks a wrong word.)"""
    import sys
    from pathlib import Path

    from data2g import cpm
    from data2g.arq import phy as PHY

    sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
    import outcome_data as O

    acc = modem.Accept.of(None, 16.0)
    for name, n in (("fsk16r25-r1/2", 2), ("fsk32r62-r1/2", 1), ("fsk32r62-r1/2", 4)):
        g = cpm.GRIDS[cpm.SPECS[name].grid]
        b = O.burst(name, n, np.random.default_rng(3))
        x = PHY.tx_audio(b).copy()
        rows = cpm.layout(g.name, cpm.stream_symbols(g.name, n - 1, False)).hdr_rows[0]
        x[rows[0] * g.T:(rows[-1] + 1) * g.T] = 0  # copy 1 faded out
        lead = 2 * FS
        x = np.concatenate([np.zeros(lead), x, np.zeros(2 * FS)])
        y = hfchannel.awgn(hfchannel.freq_shift(x, CFO_HZ), 10, seed=2, s_power=hfchannel.active_power(x))
        cand = cpm.find(g, y[:lead + cpm.hdr_span(g.name, 1) + FS], wait=True)
        assert cand is not None and cand.get("wait"), (name, cand)
        assert cpm.find(g, y[:lead + cpm.hdr_span(g.name, 1) + FS]) is None, name
        lock = cpm.find(g, y)
        assert lock is not None and lock["spec"].name == name and lock["n_data"] == n - 1, (name, lock)
        assert lock["header_end"] - lock["start"] == (cpm.layout(g.name, cpm.stream_symbols(g.name, n - 1, False))
                                                      .hdr_rows[1][-1] + 1) * g.T, name
        rx = receiver.Receiver(acc, cpm_grids=tuple(cpm.GRIDS))
        rx.band_search = True  # (under the universal front the copy lock is a CAP_NOFRONT session's)
        got = [ev for i in range(0, len(y), FS // 10) for k, ev in rx.feed(y[i:i + FS // 10]) if k == "burst"]
        ok = [ev for ev in got if ev["rx"] is not None and ev["rx"]["spec"].name == name
              and all(PHY.ModemRx(ev["rx"], {}).decode(i, s.mask_id, 0, None) == s.payload
                      for i, s in enumerate(b.slots))]
        assert ok, (name, [ev["header"]["spec"].name for ev in got])


@pytest.mark.own_sync("cpm.find / find_mid / late_lock / confirm on the burst's own copies")
def test_a_cpm_early_lock_is_let_go_when_its_second_header_copy_is_not_there():
    """An early lock (front + header copy 1) held BUSY to the end its word
    claimed whatever followed. Its mid block and second header copy are known
    tones at known rows: when the burst stops after its first copy they say
    so (cpm.confirm under CONFIRM_LLR), the lock is reported lost and BUSY
    ends within about a second of the second copy's end, not at the claimed
    end; the whole burst is received as before."""
    import sys
    from pathlib import Path

    from data2g import cpm
    from data2g.arq import phy as PHY

    sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
    import outcome_data as O

    acc = modem.Accept.of(None, 16.0)
    for name, n in (("fsk16r25-r1/2", 4), ("fsk8r50-r1/2", 4), ("fsk32r62-r1/2", 4)):
        g = cpm.GRIDS[cpm.SPECS[name].grid]
        b = O.burst(name, n, np.random.default_rng(3))
        lay = cpm.layout(g.name, cpm.stream_symbols(g.name, n - 1, False))
        lead = 2 * FS
        for stops in (False, True):
            x = PHY.tx_audio(b).copy()
            if stops:
                x[(lay.hdr_rows[0][-1] + 1) * g.T:] = 0
            x = np.concatenate([np.zeros(lead), x, np.zeros(2 * FS)])
            y = hfchannel.awgn(hfchannel.freq_shift(x, CFO_HZ), 10, seed=2, s_power=hfchannel.active_power(PHY.tx_audio(b)))
            rx = receiver.Receiver(acc, cpm_grids=tuple(cpm.GRIDS))
            got, busy_until = [], 0
            for i in range(0, len(y), FS // 10):
                got += [ev for k, ev in rx.feed(y[i:i + FS // 10]) if k == "burst"]
                busy_until = i + FS // 10 if rx.busy else busy_until
            assert len(got) == 1 and got[0]["header"]["spec"].name == name, (name, stops, got)
            copy2_end, end = lead + (lay.hdr_rows[1][-1] + 1) * g.T, lead + lay.n * g.T
            if stops:
                assert got[0]["rx"] is None and busy_until <= copy2_end + FS < end, (name, busy_until, copy2_end, end)
            else:
                assert all(PHY.ModemRx(got[0]["rx"], {}).decode(i, s.mask_id, 0, None) == s.payload
                           for i, s in enumerate(b.slots)), name


@pytest.mark.own_sync("cpm.find / find_mid / late_lock / confirm on the burst's own copies")
def test_a_cpm_burst_whose_front_faded_locks_on_its_mid_block():
    """Front sync block and first header copy lost (a fade): cpm.find
    misses, find_mid locks from the mid block and both header copies (a
    short burst's mid block after its data), and the streaming receiver
    decodes the burst; noise alone finds nothing."""
    import sys
    from pathlib import Path

    from data2g import cpm
    from data2g.arq import phy as PHY

    sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
    import outcome_data as O

    acc = modem.Accept.of(None, 16.0)
    for name, n in (("fsk16r25-r1/2", 3), ("fsk8r50-r1/2", 2), ("fsk32r62-r1/2", 1), ("fsk32r62-r1/2", 4)):
        g = cpm.GRIDS[cpm.SPECS[name].grid]
        b = O.burst(name, n, np.random.default_rng(3))
        x = PHY.tx_audio(b).copy()
        lay = cpm.layout(g.name, cpm.stream_symbols(g.name, n - 1, False))
        x[:(lay.hdr_rows[0][-1] + 1) * g.T] = 0  # front and copy 1 faded out
        lead = 2 * FS
        x = np.concatenate([np.zeros(lead), x, np.zeros(2 * FS)])
        y = hfchannel.awgn(hfchannel.freq_shift(x, CFO_HZ), 10, seed=2, s_power=hfchannel.active_power(x))
        assert cpm.find(g, y) is None, name
        lock = cpm.find_mid(g, y)
        assert lock is not None and lock["spec"].name == name and lock["n_data"] == n - 1, (name, lock)
        assert abs(lock["start"] - lead) < g.T // 4, (name, lock["start"])
        rx = receiver.Receiver(acc, cpm_grids=tuple(cpm.GRIDS))
        rx.band_search = True  # (under the universal front the copy lock is a CAP_NOFRONT session's)
        got = [ev for i in range(0, len(y), FS // 10) for k, ev in rx.feed(y[i:i + FS // 10]) if k == "burst"]
        ok = [ev for ev in got if ev["rx"] is not None and ev["rx"]["spec"].name == name
              and all(PHY.ModemRx(ev["rx"], {}).decode(i, s.mask_id, 0, None) == s.payload
                      for i, s in enumerate(b.slots))]
        assert ok, (name, [ev["header"]["spec"].name for ev in got])
    y = np.random.default_rng(4).normal(size=60 * FS)
    assert all(cpm.find_mid(g, y[i:i + 2 * FS]) is None for g in cpm.GRIDS.values() for i in range(0, len(y), 2 * FS))


@pytest.mark.parametrize("kind", ["ofdm", "cpm"])
def test_a_burst_joined_partway_reads_as_data2g_on_air(kind):
    """A burst heard from its middle (no preamble, header or copy: one that
    began while we transmitted): with `sense`, data2g_on_air and BUSY
    hold while it lasts and let go soon after; noise before it never reads.
    Without `sense`, data2g_on_air is just a lock (busy)."""
    from data2g import cpm
    from data2g.arq.policy import slots_for
    from data2g.config import PROFILE

    if kind == "cpm" and PROFILE == "fm":
        pytest.skip("FM has no CPM")
    rng = np.random.default_rng(1)
    if kind == "ofdm":
        spec = SUBMODES["qpsk-r1/2"]
        x = modem.modulate([rng.bytes(codes.payload_bytes(spec)) for _ in range(slots_for(spec, 12.0))], spec)
    else:
        g = cpm.GRIDS["c16r25"]
        x = cpm.bandpass(g, cpm.tones(g, rng.integers(0, g.m, 300)))
    x = x[3 * FS:9 * FS]
    # seed 6 (seed 5 happened to trigger a random suspect false preamble lock on the cut fk3d2 tail at t=15.2)
    y = hfchannel.awgn(hfchannel.freq_shift(np.concatenate([np.zeros(8 * FS), x, np.zeros(5 * FS)]), 31.0), 0,
                       seed=6, s_power=hfchannel.active_power(x))
    grids = () if PROFILE == "fm" else tuple(cpm.GRIDS)
    for sense in (True, False):
        rx = receiver.Receiver(modem.Accept.of(None, 16.0), cpm_grids=grids)
        rx.sense = sense
        on = []
        for i in range(0, len(y), FS // 10):
            rx.feed(y[i:i + FS // 10])
            on.append((i / FS, rx.data2g_on_air, rx.busy, rx.channel_busy))
        if not sense:
            assert all(a == b for _, a, b, _ in on)
            continue
        assert not any(a or c for t, a, _, c in on if t < 8.0)
        assert all(a for t, a, _, _ in on if 10.0 <= t < 14.0)
        assert not any(a or c for t, a, _, c in on if t >= 17.0)
        # BUSY with it, while nothing is locked (a lock keeps its own pilots-or-energy rule)
        assert all(c for t, a, b, c in on if 10.0 <= t < 14.0 and not b)


@pytest.mark.hf_only("the universal front's sense gate (data2g.front: HF)")
@pytest.mark.python_only("watches Python's band detectors; native's skip is receiver.cpp sense_on_air's (the CM4 bench)")
def test_sense_gate_reopening_skips_the_detectors_ahead():
    """Under the front, `sense` feeds the band detectors only while the energy gate is open. Reopened after a
    long quiet stretch, they skip to the newest audio (REOPEN_BACK) and are fed in real time from there, no
    feed past REOPEN_BACK and their own overlap (catching up on the last PRESENCE_S was 1.4-2.0 s in one feed on a
    CM4, #384); the readings, from what has come in since, still read the burst."""
    from data2g.arq.policy import slots_for

    rng = np.random.default_rng(1)
    spec = SUBMODES["qpsk-r1/2"]
    x = modem.modulate([rng.bytes(codes.payload_bytes(spec)) for _ in range(slots_for(spec, 12.0))], spec)[3 * FS:9 * FS]
    y = hfchannel.awgn(np.concatenate([np.zeros(30 * FS), x, np.zeros(2 * FS)]), 0, seed=6,
                       s_power=hfchannel.active_power(x))
    rx = receiver.Receiver(modem.Accept.of(None, 16.0))
    rx.sense = True
    longest = {}  # per detector, the most audio one feed() call took

    def watch(b, d):
        f = d.feed

        def feed(z):
            longest[b] = max(longest.get(b, 0), len(z))
            return f(z)
        d.feed = feed

    for b, d in rx.detectors.items():
        watch(b, d)
    bound = rx.REOPEN_BACK + 2 * max(d.span for d in rx.detectors.values())
    on = []
    for i in range(0, len(y), FS // 10):
        rx.feed(y[i:i + FS // 10])
        on.append((i / FS, rx.data2g_on_air))
    assert longest  # the gate reopened and fed them
    for b in rx.detectors:
        assert longest.get(b, 0) <= bound, (b, longest.get(b))
    # read within 2 s of the burst's start, and held to its end
    first = next(t for t, a in on if t >= 30.0 and a)
    assert first < 32.0 and all(a for t, a in on if first <= t < 36.0), first


@pytest.mark.hf_only("CPM and HF interference presets")
@pytest.mark.parametrize("kind", ["carriers", "edge", "qrm_wide", "imp_long", "carrier_1500", "ssb_400_2200"])
def test_interference_does_not_stick_busy(kind):
    """Regression for PR #234 / #270: steady/dual carriers, band-limited QRM,
    long impulse trains and narrow SSB passbands must not hold channel_busy or
    data2g_on_air stuck on (< 1% false-alarm time)."""
    from scipy import signal as sps

    from data2g import cpm, interference

    dur = 20.0
    n = int(dur * FS)
    rng = np.random.default_rng(100)
    if kind in interference.PRESETS:
        x = rng.normal(size=n) + interference.Interference(
            interference.PRESETS[kind], seed=6, horizon=dur).render(0.0, n, 1.0)
    elif kind == "carrier_1500":
        t = np.arange(n) / FS
        p = 10 ** (20.0 / 10) * (1.0 / (FS / 2)) * 50.0
        x = rng.normal(size=n) + np.sqrt(2 * p) * np.cos(2 * np.pi * 1500.0 * t + 0.7)
    else:
        sos = sps.butter(6, [400, 2200], btype="bandpass", fs=FS, output="sos")
        x = sps.sosfilt(sos, rng.normal(size=n + FS))[FS:]

    rx = receiver.Receiver(modem.Accept.of(None, 16.0), cpm_grids=tuple(cpm.GRIDS))
    rx.sense = True
    busy = total = 0
    for i in range(0, n, FS // 10):
        rx.feed(x[i:i + FS // 10])
        if i >= 3 * FS:
            total += 1
            busy += int(rx.channel_busy or rx.data2g_on_air)
    assert busy / total <= 0.01, (kind, busy, total)


@pytest.mark.parametrize("patched", [False, True])
def test_sense_holds_after_a_reset_until_a_full_reading(patched):
    """After a reset (our own transmission, unheard) data2g_on_air holds
    until SENSE_BLIND_S of audio is in (a burst that began under it could not
    read yet), then lets go on noise; BUSY doesn't (the host would see it
    after every burst of ours); never held without `sense`.
    `patched`: a test's patched search keeps the Python receiver under
    --native (its `sense` once shadowed _sense: TypeError on the first hop)."""
    from data2g import cpm
    from data2g.config import PROFILE

    class Patched(receiver.Receiver):
        def _stats(self, *a, **k):
            return super()._stats(*a, **k)

    grids = () if PROFILE == "fm" else tuple(cpm.GRIDS)
    y = np.random.default_rng(6).normal(scale=0.05, size=4 * FS)
    for sense in (True, False):
        rx = (Patched if patched else receiver.Receiver)(modem.Accept.of(None, 16.0), cpm_grids=grids)
        rx.sense = sense
        rx.reset()
        on = []
        for i in range(0, len(y), FS // 10):
            rx.feed(y[i:i + FS // 10])
            on.append(((i + FS // 10) / FS, rx.data2g_on_air, rx.channel_busy))
        held = [t for t, a, _ in on if a]
        assert not any(c for _, _, c in on), on
        if sense:
            assert held and held[0] == 0.1 and max(held) <= receiver.Receiver.SENSE_BLIND_S + 0.5, on
            assert not any(a or c for t, a, c in on if t >= 2.0), on
        else:
            assert not held, on
