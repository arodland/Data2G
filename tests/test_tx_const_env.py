"""Constant-envelope TX only (REQ_TX_CONST_ENV, issue #211):
- GearShifter tx_const_env (local TX constraint) and peer_const_env (peer recommendations)
- Asymmetric CONNECT / CONNECT_ACK negotiation (both directions, including cross-mode OFDM <-> CPM)
- Live Engine audio exchange verifying the const-env station only transmits CPM while the linear peer uses OFDM
- Engine.set_tx_const_env lifecycle (idle, mid-session, CQ frames)
"""

import random

import numpy as np
import pytest

from data2g.arq import burst as B
from data2g.arq import frames as F
from data2g.arq import link as L
from data2g.arq import modes as M
from data2g.arq import policy as G
from data2g.arq import predictor as P
from data2g.arq import session as S
from data2g.arq.engine import Engine
from data2g.config import FS, PROFILE, SNR_REF_BW_HZ

from test_nod import FullRx


BLOCK = FS // 10


def _high_snr_measured():
    m = {
        "snr_est": 20.0,
        "spread_est": 0.2,
        "delay_est_ms": 0.5,
        "n0_spread_db": 0.2,
    }
    for c, v in zip(P.CONSTS, (1.99, 3.98, 5.95, 7.80)):
        m[f"mi_{c}"] = v
    return m


def _link_recording_tx(a: Engine, b: Engine, snr_db: float, seconds: float, until, seed=0):
    """Step both engines back to back, recording every non-None tx_submode seen on each."""
    rng = np.random.default_rng(seed)
    sigma = np.sqrt((FS / 2) / SNR_REF_BW_HZ / 10 ** (snr_db / 10))
    a_out = b_out = np.zeros(BLOCK)
    g = 2.2
    a_modes, b_modes = [], []
    last_a = last_b = None
    for _ in range(int(seconds * FS / BLOCK)):
        a_out, _ = a.step(g * b_out + rng.normal(0, sigma, BLOCK))
        b_out, _ = b.step(g * a_out + rng.normal(0, sigma, BLOCK))
        if a.tx_submode and a.tx_submode != last_a:
            a_modes.append(a.tx_submode)
        if b.tx_submode and b.tx_submode != last_b:
            b_modes.append(b.tx_submode)
        last_a, last_b = a.tx_submode, b.tx_submode
        if until():
            return True, a_modes, b_modes
    return False, a_modes, b_modes


@pytest.mark.hf_only("REQ_TX_CONST_ENV: CPM modes exist on HF only")
def test_shifter_tx_const_env_only_chooses_cpm():
    """With tx_const_env=True, connect_mode, choose (every escalation and even a bad
    OFDM peer recommendation) and next_capacity stay strictly within CPM modes."""
    gs = G.GearShifter()
    gs.tx_const_env = True

    for cap in (0, 1, 2):
        for tries in range(6):
            for last in (False, True):
                m = gs.connect_mode(cap, tries, last)
                assert M.is_cpm(M.MODES[m]), (cap, tries, last, m)

    ofdm_rec = M.encode("w48-64l-r1/2")
    ofdm_reply = M.encode("ack-1f")
    cpm_rec = M.encode("fsk32r62-r1/2")
    cpm_reply = M.encode("fsk8r50-r1/2")

    for cap in (0, 1, 2):
        for esc in range(5):
            for st in (
                G.StationView(cap=cap, pending=True, peer_recommend=None, peer_reply_recommend=None),
                G.StationView(cap=cap, pending=False, peer_recommend=None, peer_reply_recommend=None),
                G.StationView(cap=cap, pending=True, peer_recommend=ofdm_rec, peer_reply_recommend=ofdm_reply),
                G.StationView(cap=cap, pending=False, peer_recommend=ofdm_rec, peer_reply_recommend=ofdm_reply),
                G.StationView(cap=cap, pending=True, peer_recommend=cpm_rec, peer_reply_recommend=cpm_reply),
                G.StationView(cap=cap, pending=False, peer_recommend=cpm_rec, peer_reply_recommend=cpm_reply),
            ):
                mode, n_cw = gs.choose(st, esc)
                assert M.is_cpm(M.MODES[mode]), (cap, esc, st, mode)
                assert n_cw >= 1

    # Valid CPM recommendation within cap is honored
    mode, _ = gs.choose(G.StationView(cap=2, pending=True, peer_recommend=cpm_rec), 0)
    assert mode == "fsk32r62-r1/2"
    # next_capacity never crashes or picks OFDM when peer_recommend is None or OFDM
    assert gs.next_capacity(G.StationView(cap=2, pending=True, peer_recommend=None)) > 0
    assert gs.next_capacity(G.StationView(cap=2, pending=True, peer_recommend=ofdm_rec)) > 0


@pytest.mark.hf_only("REQ_TX_CONST_ENV: CPM modes exist on HF only")
def test_shifter_peer_const_env_only_recommends_cpm():
    """With peer_const_env=True, recommend() returns only CPM data and reply modes
    even at +20 dB AWGN where a linear peer gets high-order OFDM."""
    lin = G.GearShifter()
    ce = G.GearShifter()
    ce.peer_const_env = True

    # Before any measurement: fallback is CPM
    for cap in (0, 1, 2):
        d, _, r = ce.recommend(G.StationView(cap=cap))
        assert M.is_cpm(M.MODES[M.decode(d)]) and M.is_cpm(M.MODES[M.decode(r)])
        assert M.is_cpm(M.MODES[ce.peer_connect_mode(cap)])
        assert not M.is_cpm(M.MODES[lin.peer_connect_mode(cap)])

    # After observing a strong +20 dB AWGN burst
    lin.observe(_high_snr_measured(), "fsk16r25-r1/2", 1.0)
    ce.observe(_high_snr_measured(), "fsk16r25-r1/2", 1.0)

    d_lin, _, r_lin = lin.recommend(G.StationView(cap=2))
    assert not M.is_cpm(M.MODES[M.decode(d_lin)]), f"expected OFDM for linear peer, got {M.decode(d_lin)}"

    for cap in (0, 1, 2):
        d_ce, _, r_ce = ce.recommend(G.StationView(cap=cap))
        dm, rm = M.decode(d_ce), M.decode(r_ce)
        assert M.is_cpm(M.MODES[dm]) and M.is_cpm(M.MODES[rm]), (cap, dm, rm)
        assert M.width_hz(M.MODES[dm]) <= M.CAP_HZ[cap]
        assert M.width_hz(M.MODES[rm]) <= M.CAP_HZ[cap]


@pytest.mark.hf_only("REQ_TX_CONST_ENV: CPM modes exist on HF only")
def test_session_asymmetric_handshake_and_nak():
    """Both directions of linear <-> const-env handshake, cross-mode CONNECT/CONNECT_ACK,
    CPM refusal of OFDM CONNECT, and peer_const_env reset on close."""
    # 1. Linear caller -> const-env callee: OFDM CONNECT answered by CPM CONNECT_ACK
    pa, pb = G.GearShifter(), G.GearShifter()
    pb.tx_const_env = True
    a = S.Session("W1AW", pa, rng=random.Random(1))
    b = S.Session("K2XYZ", pb, rng=random.Random(2))
    b.tx_const_env = True
    b.listen()
    a.connect("K2XYZ", 2, 0.0)
    conn = a.poll(0.0)
    assert not M.is_cpm(M.MODES[conn.submode])  # linear caller starts in OFDM
    a.on_tx_end(conn, 0.5)
    pb.observe(_high_snr_measured(), conn.submode, 0.5)
    b.on_rx(FullRx(conn), 0.5)
    ack = b.poll(0.5)
    assert b.state == S.CONNECTED and ack is not None
    assert M.is_cpm(M.MODES[ack.submode])  # const-env callee answers in CPM
    assert not pb.peer_const_env and pb.tx_const_env
    pa.observe(_high_snr_measured(), ack.submode, 1.0)
    a.on_rx(FullRx(ack), 1.0)
    assert a.state == S.CONNECTED
    assert (a.peer_req & F.REQ_TX_CONST_ENV) and pa.peer_const_env and not pa.tx_const_env
    assert a.station.esc_floor == 0  # strong path: linear caller not pinned to robust floor
    assert b.station.esc_floor == 0

    # Complete one turn, then close: resets peer_const_env but preserves local tx_const_env
    first_a = a.poll(1.0)
    assert first_a is not None
    b.on_rx(FullRx(first_a), 1.5)
    reply_b = b.poll(1.5)
    assert reply_b is not None and M.is_cpm(M.MODES[reply_b.submode])
    a.on_rx(FullRx(reply_b), 2.0)
    a.disconnect()
    disc = a.poll(2.0)
    assert disc is not None
    b.on_rx(FullRx(disc), 2.5)
    dack = b.poll(2.5)
    assert dack is not None and M.is_cpm(M.MODES[dack.submode])  # DISC_ACK also CPM
    a.on_rx(FullRx(dack), 3.0)
    assert a.state == S.CLOSED and not pa.peer_const_env
    assert b.state == S.CLOSED and pb.tx_const_env

    # 2. Const-env caller -> linear callee: CPM CONNECT, linear callee not pinned on strong path
    pa2, pb2 = G.GearShifter(), G.GearShifter()
    pa2.tx_const_env = True
    a2 = S.Session("W1AW", pa2, rng=random.Random(3))
    b2 = S.Session("K2XYZ", pb2, rng=random.Random(4))
    a2.tx_const_env = True
    b2.listen()
    a2.connect("K2XYZ", 2, 0.0)
    conn2 = a2.poll(0.0)
    assert M.is_cpm(M.MODES[conn2.submode])
    a2.on_tx_end(conn2, 0.5)
    pb2.observe(_high_snr_measured(), conn2.submode, 0.5)
    b2.on_rx(FullRx(conn2), 0.5)
    ack2 = b2.poll(0.5)
    assert b2.state == S.CONNECTED and ack2 is not None
    assert (b2.peer_req & F.REQ_TX_CONST_ENV) and pb2.peer_const_env and not pb2.tx_const_env
    assert b2.station.esc_floor == 0
    pa2.observe(_high_snr_measured(), ack2.submode, 1.0)
    a2.on_rx(FullRx(ack2), 1.0)
    assert a2.state == S.CONNECTED and not pa2.peer_const_env
    # Caller's first burst is CPM; linear callee must still not escalate its floor on a strong path
    first = a2.poll(1.0)
    assert first is not None and M.is_cpm(M.MODES[first.submode])
    pb2.observe(_high_snr_measured(), first.submode, 6.0)
    b2.on_rx(FullRx(first), 6.0)
    assert b2.station.esc_floor == 0

    # 3. Const-env station refusing an OFDM CONNECT sends CONNECT_NAK in CPM
    pb3 = G.GearShifter()
    pb3.tx_const_env = True
    b3 = S.Session("K2XYZ", pb3, rng=random.Random(5))
    b3.tx_const_env = True
    # not listening -> NAK_NOT_LISTENING
    a3 = S.Session("W1AW", G.GearShifter(), rng=random.Random(6))
    a3.connect("K2XYZ", 2, 0.0)
    conn3 = a3.poll(0.0)
    assert not M.is_cpm(M.MODES[conn3.submode])
    b3.on_rx(FullRx(conn3), 0.5)
    nak = b3.poll(0.5)
    assert nak is not None and M.is_cpm(M.MODES[nak.submode])


@pytest.mark.hf_only("REQ_TX_CONST_ENV: CPM modes exist on HF only")
def test_engine_set_tx_const_env_lifecycle_and_cq():
    """Engine.set_tx_const_env: idle session updated at once (and CQ goes in CPM);
    toggling mid-session takes effect from the next session."""
    a = Engine("W1AW", seed=1)
    assert not a.tx_const_env and not a.session.tx_const_env
    assert not (a.session.local_req() & F.REQ_TX_CONST_ENV)

    a.set_tx_const_env(True)
    assert a.tx_const_env and a.session.tx_const_env
    assert a.session.local_req() & F.REQ_TX_CONST_ENV
    assert M.is_cpm(M.MODES[a.session.policy.connect_mode(2)])

    # CQ frame goes in CPM
    a.send_cq("W1AW", 2)
    a.step(np.zeros(BLOCK))
    assert a.tx_submode is not None and M.is_cpm(M.MODES[a.tx_submode])


@pytest.mark.hf_only("REQ_TX_CONST_ENV: CPM modes exist on HF only")
@pytest.mark.parametrize("const_env_caller", [False, True], ids=["linear_calls_const_env", "const_env_calls_linear"])
def test_engine_asymmetric_audio_exchange(const_env_caller):
    """End-to-end audio session between a const-env station and a linear station:
    data moves both ways, the const-env station transmits ONLY CPM bursts, and
    the linear station transmits OFDM data bursts."""
    a, b = Engine("W1AW", seed=11), Engine("K2XYZ", seed=12)
    if const_env_caller:
        a.set_tx_const_env(True)
    else:
        b.set_tx_const_env(True)
    b.listen()
    a.connect("K2XYZ", 2)

    ok, a_m1, b_m1 = _link_recording_tx(
        a, b, 15.0, 45.0, lambda: a.session.state == S.CONNECTED and b.session.state == S.CONNECTED, seed=1
    )
    assert ok, f"failed to connect: a={a.session.state} b={b.session.state}"

    # Toggling mid-session does not affect the active session
    ce_eng = a if const_env_caller else b
    ce_eng.set_tx_const_env(False)
    assert not ce_eng.tx_const_env and ce_eng.session.tx_const_env

    up = b"Hello from caller to callee over asymmetric constant-envelope link! " * 8
    down = b"Reply from callee back to caller with full payload verification! " * 8
    a.session.write(up)
    b.session.write(down)
    got_a, got_b = bytearray(), bytearray()

    def done():
        got_a.extend(a.session.read())
        got_b.extend(b.session.read())
        return len(got_b) >= len(up) and len(got_a) >= len(down)

    ok, a_m2, b_m2 = _link_recording_tx(a, b, 15.0, 180.0, done, seed=2)
    assert ok, f"transfer incomplete: got_b={len(got_b)}/{len(up)} got_a={len(got_a)}/{len(down)}"
    assert bytes(got_b) == up and bytes(got_a) == down

    a.session.disconnect()
    ok, a_m3, b_m3 = _link_recording_tx(
        a, b, 15.0, 60.0, lambda: a.session.state == S.CLOSED and b.session.state == S.CLOSED, seed=3
    )
    assert ok, f"disconnect incomplete: a={a.session.state} b={b.session.state}"

    a_all, b_all = a_m1 + a_m2 + a_m3, b_m1 + b_m2 + b_m3
    ce_modes, lin_modes = (a_all, b_all) if const_env_caller else (b_all, a_all)
    assert ce_modes, "const-env station transmitted no bursts"
    assert all(M.is_cpm(M.MODES[m]) for m in ce_modes), f"const-env station transmitted non-CPM: {ce_modes}"
    assert any(not M.is_cpm(M.MODES[m]) for m in lin_modes), f"linear station never used OFDM: {lin_modes}"


def test_fm_rejects_req_tx_const_env():
    """FM profile has no CPM modes, so SUPPORTED_REQ excludes REQ_TX_CONST_ENV."""
    if PROFILE == "fm":
        assert not (F.SUPPORTED_REQ & F.REQ_TX_CONST_ENV)
    else:
        assert F.SUPPORTED_REQ & F.REQ_TX_CONST_ENV
