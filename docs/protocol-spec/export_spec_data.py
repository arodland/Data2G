#!/usr/bin/env python3
"""Deterministically export machine-readable reference data, golden test
vectors, and vector PDF illustrations for the Data2G 1.1 Protocol
Specification from the normative Python reference implementation (`data2g/`).

Run from anywhere using `.venv/bin/python`:
    .venv/bin/python docs/protocol-spec/export_spec_data.py
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

# Enforce the HF profile and clear any study overrides before importing data2g.
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-data2g-spec")
os.environ["DATA2G_PROFILE"] = "hf"
for _var in (
    "DATA2G_PREAMBLE_REPEATS",
    "DATA2G_RS",
    "DATA2G_NCP",
    "DATA2G_ACQUIRE_REACH_HZ",
    "DATA2G_SYMBOL_NOISE",
    "DATA2G_SPREAD_WINDOW",
    "DATA2G_EST_WINDOW",
    "DATA2G_DECODE_EARLY",
    "DATA2G_FCENTER",
    "DATA2G_SYMS_PER_FRAME",
    "DATA2G_DEFAULT_SPREAD_HZ",
    "DATA2G_CARRIER0",
):
    os.environ.pop(_var, None)

SPEC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SPEC_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

import data2g
from data2g import (
    codes,
    config,
    constellation,
    cpm,
    cwid,
    front,
    gfldpc,
    hand,
    handcall,
    kisslink,
    ldpc,
    modem,
    polar,
    singlecarrier,
)
from data2g.arq import burst as arq_burst
from data2g.arq import frames as arq_frames
from data2g.arq import modes as arq_modes
from data2g.arq import nod as arq_nod
from data2g.arq import phy as arq_phy
from data2g.arq import session as arq_session

assert str(REPO_ROOT) in Path(data2g.__file__).resolve().as_posix(), (
    f"Imported data2g from {data2g.__file__}, expected inside {REPO_ROOT}"
)
assert config.PROFILE == "hf" and config.PROTOCOL_VERSION == 16

DATA_DIR = SPEC_DIR / "data"
FIG_DIR = SPEC_DIR / "figures"
RELEASE = "1.1.0"  # the release specified, whose version number tools/bump_version.sh sets later
SINGLE = arq_modes.SINGLE  # sc24-* and sc5-*; not the 2800 Hz study modes, which no session uses


def _write_json(path: Path, obj: dict) -> None:
    text = json.dumps(obj, indent=2, sort_keys=False) + "\n"
    path.write_text(text, encoding="utf-8")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# 1. Machine-readable JSON reference tables
# ---------------------------------------------------------------------------


def export_ofdm_header_codes() -> None:
    bands_out = {}
    for bname in ("w", "w48", "n10"):
        b = config.BANDS[bname]
        G = modem.header_code(bname)
        cw_bits = config.CW_BITS.get(bname, 6)
        idx_bits = 10 - cw_bits
        valid = [int(w) for w in modem._valid_words(bname)]
        bands_out[bname] = {
            "nc": b.nc,
            "header_syms": b.header_syms,
            "coded_bits": int(G.shape[1]),
            "submode_bits": idx_bits,
            "n_cw_bits": cw_bits,
            "crc_bits": 6,
            "crc6_poly": "x^6 + x + 1 (0x03)",
            "crc6_seed": int((config.PROTOCOL_VERSION ^ config.PROFILE_TAG) & 0x3F),
            "header_layout_is_pilot": [bool(x) for x in modem.header_layout(bname)],
            "has_second_copy": bname in config.HEADER_COPY_BANDS,
            "second_copy_after_data_frames": (
                config.HEADER_COPY_AFTER if bname in config.HEADER_COPY_BANDS else None
            ),
            "connect_pseudo_index": (
                15 if bname == "w" else (31 if bname == "n10" else None)
            ),
            "generator_matrix_16xN": G.astype(int).tolist(),
            "valid_16bit_words": valid,
        }
    _write_json(
        DATA_DIR / "ofdm_header_codes.json",
        {
            "format": "Data2G 1.1 OFDM PHY Header Generator Matrices",
            "protocol_version": config.PROTOCOL_VERSION,
            "profile": "hf",
            "word_bit_order": "MSB first: bit 15 down to bit 0; coded = (word_bits @ G) mod 2",
            "qpsk_mapping": "Pairs of coded bits (b_{2k}, b_{2k+1}) mapped via gray-qam4 across carriers k=0..nc-1, symbol by symbol",
            "sync_bands": bands_out,
        },
    )


def export_floor_and_cpm_headers() -> None:
    fg = front.floor_code()
    ng = front.narrow_code()

    # c32r62 uses the light front F3 followed by its own 16-symbol 32-ary header copies and mid Costas block.
    g32 = cpm.GRIDS["c32r62"]
    c32_words = []
    for spec, n_data, dup, conn_hash, tones in cpm._all_words("c32r62"):
        word = cpm._header_word_for(spec, n_data, dup, conn_hash)
        c32_words.append(
            {
                "mode": spec.name,
                "mode_index": spec.index,
                "dup": bool(dup),
                "n_data": int(n_data),
                "connect_hash": conn_hash,
                "word_16bit_hex": f"0x{word:04x}",
                "word_16bit": int(word),
                "tones_16sym": [int(t) for t in tones],
            }
        )

    _write_json(
        DATA_DIR / "floor_and_cpm_headers.json",
        {
            "format": "Data2G 1.1 Universal Front, Floor/Narrow Header Codes, and c32r62 CPM Header Table",
            "f8r50_family": {
                "grid": {"tones": 8, "rate_hz": 50.0, "f0_hz": float(front.OFDM_GRID.f0), "T_samples": front.OFDM_GRID.T},
                "patterns": {
                    f"F{i}": {
                        "assignment": (
                            front.FAMILY_NAMES[i] if i < len(front.FAMILY_NAMES) else "reserved"
                        ),
                        "tones": list(pat),
                    }
                    for i, pat in enumerate(front.FAMILY)
                },
            },
            "floor_head": {
                "grid": {"tones": 16, "rate_hz": 25.0, "f0_hz": float(front.FLOOR_GRID.f0), "T_samples": front.FLOOR_GRID.T},
                "C_tones": list(front.FLOOR),
                "C_mid_tones": list(front.FLOOR_MID),
                "floor_mid_offset_samples": front.FLOOR_MID_AT,
                "crc8_poly_hex": f"0x{front.CRC8_POLY:02x}",
                "crc8_init_hex": f"0x{front.CRC8_INIT:02x}",
                "floor_modes_by_code": {str(i): name for i, name in enumerate(front.FLOOR_MODES)}
                | {"14": "MODE_CALL (Hand Call)", "15": "MODE_CONNECT (CPM CONNECT)"},
                "connect_grids_by_msb": {str(i): g for i, g in enumerate(front.CONNECT_GRIDS)},
                "generator_matrix_20x96": fg.astype(int).tolist(),
            },
            "narrow_200hz_head": {
                "tone_offset_on_floor_grid": front.NARROW_LO,
                "tones_used": front.NARROW_M,
                "freq_offset_hz": float(front.NARROW_OFFSET_HZ),
                "N_tones_on_floor_grid": list(front.NARROW),
                "generator_matrix_20x32_mod7": ng.astype(int).tolist(),
            },
            "hold_seconds_table_64": [round(float(x), 6) for x in front.HOLD_S],
            "c32r62_light_front_cpm": {
                "front_pattern": "F3",
                "header_len_syms": cpm.hdr_len(g32),
                "mid_sync_block_tones": [int(t) for t in cpm.mid_block(g32)],
                "valid_header_words": c32_words,
            },
        },
    )


def export_constellations() -> None:
    names = [
        "gray-qam4",
        "gray-qam16",
        "c64-w48-r12",
        "c64-w48-r712",
        "c64-w48-r23",
        "c64-w48-r34",
        "c256-w48-r58",
        "c8-psk",
        "c16-sc-r23",
        "c16-sc-r34",
        "c32-sc-r34",
        "c64-sc-r34",
        "c256-sc-r34",
        "c256-sc-r56",
    ]
    out = {}
    for name in names:
        pts = constellation.load(name)
        dirs = constellation.ace_dirs(name)
        m = constellation.bits_per_symbol(pts)
        points_list = []
        for idx in range(len(pts)):
            bits_str = format(idx, f"0{m}b")
            d0, d1 = dirs[idx, 0], dirs[idx, 1]
            ace_vecs = []
            if abs(d0) > 0:
                ace_vecs.append([float(d0.real), float(d0.imag)])
            if abs(d1) > 0 and d1 != d0:  # (an edge point's one ray is there twice)
                ace_vecs.append([float(d1.real), float(d1.imag)])
            points_list.append(
                {
                    "index": idx,
                    "bits_msb_first": bits_str,
                    "I": float(pts[idx].real),
                    "Q": float(pts[idx].imag),
                    "ace_unit_dirs": ace_vecs,
                }
            )
        out[name] = {
            "bits_per_symbol": m,
            "num_points": len(pts),
            "mean_power": float(np.mean(np.abs(pts) ** 2)),
            "points": points_list,
        }
    _write_json(
        DATA_DIR / "constellations.json",
        {
            "format": "Data2G 1.1 Signal Constellations and ACE Directions",
            "bit_mapping_rule": "Point i carries the m-bit binary representation of i, MSB first.",
            "constellations": out,
        },
    )


def export_clip_and_levels() -> None:
    ofdm_modes = {}
    for name, s in config.SUBMODES.items():
        cc = s.clip
        ace_g = config.ace_bb_gain(constellation.bits_per_symbol(constellation.load(s.constellation)), s.headroom) if s.ace else None
        ofdm_modes[name] = {
            "band": s.band,
            "sync_band": s.sync_band,
            "headroom_db": float(s.headroom),
            "overshoot": list(config.BANDS[s.band].clip_overshoot),
            "ace_closing": list(s.ace),
            "bussgang_gain": float(cc.gain),
            "bussgang_gain_1frame": float(cc.gains[1]),
            "clip_noise_ratio": float(cc.ratio),
            "clip_sdr_db": round(float(-10 * np.log10(cc.ratio)), 4),
            "post_clip_peak_db": float(config.clip_peak_db(s.band, s.headroom, s.ace, s.constellation)),
            "tx_regrowth_db_by_cap": [float(config.tx_regrowth_db(name, c)) for c in (0, 1, 2)],
            "tx_front_db_by_cap": [float(config.tx_front_db(name, c)) for c in (0, 1, 2)],
            "measured_burst_peak_db": float(arq_phy.peak_db(name, 2)),
            "ace_pass_gains": None if ace_g is None else list(ace_g),
        }
    cpm_modes = {}
    for name, s in cpm.SPECS.items():
        cpm_modes[name] = {
            "grid": s.grid,
            "tx_regrowth_db_by_cap": [float(config.tx_regrowth_db(name, c)) for c in (0, 1, 2)],
            "tx_front_db_by_cap": [float(config.tx_front_db(name, c)) for c in (0, 1, 2)],
            "measured_burst_peak_db_by_cap": [float(arq_phy.peak_db(name, c)) for c in (0, 1, 2)],
        }
    _write_json(
        DATA_DIR / "clip_and_levels.json",
        {
            "format": "Data2G 1.1 Transmitter Conditioning, Regrowth, Front Levels, and Demapper Bussgang Constants",
            "ofdm_submodes": ofdm_modes,
            "cpm_modes": cpm_modes,
            "single_carrier_modes": {
                name: {
                    "band": s.band,
                    "headroom_db": float(s.headroom),
                    "tx_regrowth_db": float(s.regrowth),
                    "clip_passes_max": singlecarrier.PASSES,
                    "measured_burst_peak_db": float(arq_phy.peak_db(name, 2)),
                }
                for name, s in SINGLE.items()
            },
        },
    )


def export_ldpc_shifts() -> None:
    tabs = ldpc.tables()
    used_pairs = {}
    submode_map = {}
    for name, s in {**config.SUBMODES, **SINGLE}.items():
        if s.code != "ldpc":
            continue
        c = codes.ldpc_code(s)
        bg = 1 if c.kb == 22 else 2
        key = f"bg{bg}_z{c.z}"
        used_pairs.setdefault(key, []).append(name)
        submode_map[name] = {
            "base_graph": bg,
            "Z": int(c.z),
            "kb": int(c.kb),
            "k": int(c.k),
            "n": int(c.n),
            "mb_active_rows": int(c.mb),
            "mother_n": int(c.mother().n),
            "punctured_prefix_bits": int(2 * c.z),
            "filler_zero_bits": int(c.kb * c.z - c.k),
            "shift_table_key": key,
        }

    shift_tables = {}
    for key in sorted(k for k in tabs if not k.startswith("mask")):
        bg_str, z_str = key.split("_")
        bg = int(bg_str.lstrip("bg"))
        z = int(z_str.lstrip("z"))
        mat = tabs[key]
        shift_tables[key] = {
            "base_graph": bg,
            "Z": z,
            "rows": int(mat.shape[0]),
            "cols": int(mat.shape[1]),
            "kb": ldpc.KB[bg],
            "used_by_hf_modes": used_pairs.get(key, []),
            "shifts": mat.astype(int).tolist(),
        }

    _write_json(
        DATA_DIR / "ldpc_shifts.json",
        {
            "format": "Data2G 1.1 Binary Quasi-Cyclic LDPC Base Graphs and Shift Tables",
            "circulant_convention": (
                "Entry s >= 0 at base (r, c) connects check (r*Z + i) to variable (c*Z + ((i + s) mod Z)) "
                "for i in 0..Z-1; s == -1 is an all-zero ZxZ block."
            ),
            "rate_matching": (
                "Information bits u[0..k-1] occupy columns 0..k-1; columns k..kb*Z-1 are known zero fillers "
                "(never transmitted); columns 0..2*Z-1 are punctured (never transmitted). Transmitted bits at RV r "
                "are indices ((r*n + j) mod mother_n) of the mother code's sent vector."
            ),
            "submode_parameters": submode_map,
            "shift_tables": shift_tables,
        },
    )


def export_gf_codes() -> None:
    gf_out = {}
    exported = {}
    for name, s in cpm.SPECS.items():
        src_name = s.gf or s.name
        c = codes.gf_code(s)
        if src_name not in exported:
            exported[src_name] = {
                "p": int(c.p),
                "q": int(c.q),
                "primitive_poly_int": int(gfldpc.POLY[c.p]),
                "primitive_poly_bin": bin(gfldpc.POLY[c.p]),
                "mother_n_syms": int(c.n),
                "core_n0_syms": int(c.core_n),
                "k_info_syms": int(c.k),
                "m_total_checks": int(c.m),
                "dmax_check_degree": int(c.chk_var.shape[1]),
                "info_symbol_positions": [int(x) for x in c.info],
                "core_parity_pivot_positions": [int(x) for x in c.parity],
                "chk_var": c.chk_var.astype(int).tolist(),
                "chk_h": c.chk_h.astype(int).tolist(),
            }
        gf_out[name] = {
            "grid": s.grid,
            "k_bits": int(s.k),
            "payload_bytes": int(codes.payload_bytes(s)),
            "crc_bits": int(codes.crc_bits(s)),
            "transmitted_syms_per_cw": int(s.n_sym),
            "coded_bits_per_cw": int(s.coded_bits),
            "code_table": src_name,
        }

    _write_json(
        DATA_DIR / "gf_codes.json",
        {
            "format": "Data2G 1.1 Non-Binary GF(2^p) LDPC Mother Codes for CPM Data Modes",
            "field_representation": (
                "Elements 0..q-1 represent polynomials over GF(2) reduced modulo primitive_poly_int; "
                "addition is bitwise XOR."
            ),
            "modes": gf_out,
            "code_tables": exported,
        },
    )


def export_submode_formats() -> None:
    entries = {}
    all_specs = (
        [(name, s, "ofdm") for name, s in config.SUBMODES.items()]
        + [(name, s, "cpm_data") for name, s in cpm.SPECS.items()]
        + [(s.name, s, "cpm_ctl") for s in cpm.CTL.values()]
        + [(name, s, "single_carrier") for name, s in SINGLE.items()]
    )
    for name, s, kind in all_specs:
        perm = codes.interleaver(s)
        rec = {
            "kind": kind,
            "band_or_grid": s.band,
            "header_index": int(s.index),
            "code": s.code,
            "constellation": s.constellation,
            "k_bits": int(s.k),
            "crc_bits": int(codes.crc_bits(s)),
            "payload_bytes": int(codes.payload_bytes(s)),
            "coded_bits": int(s.coded_bits),
            "interleaver_unit": "gf_symbols" if s.code == "gf" else "coded_bits",
            "interleaver_len": int(len(perm)),
            "perm": [int(x) for x in perm],
        }
        if s.code == "polar":
            pc = codes.polar_code(s)
            rec["polar"] = {
                "mother_N": int(pc.n),
                "transmitted_E": int(pc.e),
                "info_pos": [int(x) for x in pc.info_pos],
                "punctured_pos": [int(x) for x in pc.punctured],
                "sent_pos": [int(x) for x in pc.sent],
                "polar_order": [int(x) for x in codes.polar_order(s)],
            }
        entries[name] = rec

    _write_json(
        DATA_DIR / "submode_formats.json",
        {
            "format": "Data2G 1.1 Frozen Interleaver Permutations and Polar Code Information Sets",
            "interleaver_rule": (
                "out_mapped[i] = coded[perm[i]], where coded has length coded_bits (binary LDPC/Polar) "
                "or n_sym (GF(M) LDPC)."
            ),
            "polar_rule": (
                "Given k scrambled info bits b[0..k-1], u_info = b[polar_order] is placed at u[info_pos] "
                "(all other u positions frozen to 0), transformed via x = u * F^(kron n) mod 2, "
                "and transmitted bits are x[sent_pos] prior to perm interleaving."
            ),
            "specs": entries,
        },
    )


def _sc_generator(hdr: int) -> np.ndarray:
    """(HDR_BITS, 2 hdr) the header's code, read back from its words: row i is what bit i (0: the lowest) adds."""
    words = singlecarrier.header_words(hdr)
    bits = np.stack([words.real > 0, words.imag > 0], axis=-1).reshape(len(words), -1).astype(int)
    G = bits[1 << np.arange(singlecarrier.HDR_BITS)] ^ bits[0]
    v = np.arange(len(words))
    assert not bits[0].any() and np.array_equal(((v[:, None] >> np.arange(singlecarrier.HDR_BITS)) & 1) @ G % 2, bits)
    return G


def export_single_carrier() -> None:
    bands = {}
    for name in ("s24", "s5"):
        b = singlecarrier.BANDS[name]
        bands[name] = {
            "front": f"F{b.front}",
            "center_hz": b.fc,
            "symbol_rate_hz": b.rate,
            "samples_per_symbol_num_den": [b.up, b.down],
            "rolloff": b.rolloff,
            "pulse_half_span_symbols": b.span,
            "word_symbols": b.nu,
            "data_block_symbols": b.nd,
            "header_symbols": b.hdr,
            "header_copy_after_blocks": b.copy_at,
            "word_phases_turns": list(b.word or singlecarrier.WORD_PHASES),
            "clip_filter_taps": b.clip_taps,
            "clip_filter_cutoff_hz": b.width / 2,
        }
    hdrs = {b["header_symbols"] for b in bands.values()}
    assert hdrs == {singlecarrier.HDR}  # one code serves both bands
    modes = {}
    for name, s in SINGLE.items():
        modes[name] = {
            "band": s.band,
            "header_index": s.index,
            "mode_number": arq_modes.encode(name),
            "constellation": s.constellation,
            "k_bits": s.k,
            "crc_bits": int(codes.crc_bits(s)),
            "payload_bytes": int(codes.payload_bytes(s)),
            "coded_bits": s.coded_bits,
            "copies": s.copies,
            "data_symbols_per_codeword": singlecarrier.n_data(s, 1),
            "headroom_db": s.headroom,
            "tx_regrowth_db": s.regrowth,
            "always_fronted": name not in singlecarrier.FRONTLESS,
        }
    _write_json(
        DATA_DIR / "single_carrier.json",
        {
            "format": "Data2G 1.1 Single-Carrier Bands, Header Code, Modes and Recommendation Tables",
            "header_bits": singlecarrier.HDR_BITS,
            "header_value": "v = (version << 11) | (mode_index << 6) | (n_cw - 1), version 0",
            "header_rule": (
                "coded[j] = XOR over i of ((v >> i) & 1) * generator[i][j] (row 0 is the LOWEST bit of v); symbol t is "
                "((2 coded[2t] - 1) + 1j (2 coded[2t+1] - 1)) / sqrt(2), as on gray-qam4. The second copy is the first times -1."
            ),
            "header_generator_matrix_13x192": _sc_generator(singlecarrier.HDR).tolist(),
            "bands": bands,
            "modes": modes,
            "recommend_tables_by_cap": {str(c): list(t) for c, t in arq_modes.SINGLE_TABLES.items()},
        },
    )


def export_hand_formats() -> None:
    forms_out = {}
    for label, form in (("narrow_40ch", hand.NARROW), ("wide_20ch", hand.WIDE)):
        pc = hand.code(form)
        perm = hand.interleaver(form)
        chs = []
        for c in range(form.n_channels):
            fc = hand.channel_freq(c, form)
            g = hand.grid(fc, form)
            chs.append(
                {
                    "channel": c,
                    "nominal_center_hz": float(fc),
                    "f0_lowest_tone_hz": float(g.f0),
                    "highest_tone_hz": float(g.f0 + (g.m - 1) * g.rate),
                }
            )
        forms_out[label] = {
            "tones_M": hand.M,
            "rate_baud_and_spacing_hz": float(form.rate),
            "T_samples": int(round(config.FS / form.rate)),
            "blocks": int(form.blocks),
            "block_structure": "[Welch_Costas_6][Data_27]",
            "total_symbols": int(form.n_sym),
            "data_symbols": int(form.n_data),
            "duration_s": float(hand.LEN_S),
            "payload_bits": hand.PAYLOAD,
            "crc_bits": 16,
            "K_total_info_bits": hand.K,
            "E_coded_bits": int(form.e),
            "exact_centering": bool(form.exact),
            "n_channels": int(form.n_channels),
            "pitch_hz": float(form.pitch),
            "channels_within_bw": {
                "500Hz": int(hand.channels_within(500.0, form)),
                "1200Hz": int(hand.channels_within(1200.0, form)),
                "2400Hz": int(hand.channels_within(2400.0, form)),
            },
            "welch_costas_6_tones": [int(x) for x in hand.SYNC],
            "sync_symbol_indices": [int(x) for x in form.sync_rows],
            "data_symbol_indices": [int(x) for x in form.data_rows],
            "polar_mother_N": int(pc.n),
            "polar_info_pos": [int(x) for x in pc.info_pos],
            "polar_punctured_pos": [int(x) for x in pc.punctured],
            "polar_sent_pos": [int(x) for x in pc.sent],
            "bit_interleaver_perm": [int(x) for x in perm],
            "channels": chs,
        }

    call_out = {}
    for form_name, (fmt, dup) in handcall.FORMS.items():
        pc = handcall.code(fmt)
        perm = handcall.interleaver(fmt)
        kr, kt, dr = handcall.rows(fmt, dup)
        call_out[form_name] = {
            "n_data_format_code": int(fmt),
            "dup": bool(dup),
            "payload_c16r25_symbols": int(front.CALL_SYMS[fmt]),
            "total_c16r25_symbols": int(len(kr) + len(dr)),
            "duration_s": round(float((len(kr) + len(dr)) * front.FLOOR_GRID.T / config.FS), 4),
            "E_coded_bits": int(handcall.CODED[fmt]),
            "zero_pad_bits_after_E": int(len(dr) * front.FLOOR_GRID.bits - handcall.CODED[fmt]),
            "crc16_seed_hex": f"0x{handcall.CRC_SEED:04x}",
            "known_symbol_indices": [int(x) for x in kr],
            "known_symbol_tones": [int(x) for x in kt],
            "payload_symbol_indices": [int(x) for x in dr],
            "polar_mother_N": int(pc.n),
            "polar_info_pos": [int(x) for x in pc.info_pos],
            "polar_sent_pos": [int(x) for x in pc.sent],
            "bit_interleaver_perm": [int(x) for x in perm],
        }

    _write_json(
        DATA_DIR / "hand_formats.json",
        {
            "format": "Data2G 1.1 Show of Hands and Hand Call Formats",
            "note": (
                "Hand and Hand Call Polar encoders do NOT use PN9 scrambling or codes.polar_order: "
                "the 79-bit vector [payload_63_msb_first, crc16_msb_first] is placed directly at info_pos "
                "in ascending order, Polar-transformed, sliced at sent_pos, and permuted by coded[perm]."
            ),
            "hand_forms": forms_out,
            "hand_call_forms": call_out,
        },
    )


def export_zdict() -> None:
    src = REPO_ROOT / "data2g" / "arq" / "zdict.bin"
    shutil.copyfile(src, DATA_DIR / "zdict.bin")


def export_test_vectors() -> None:
    # 1. CRCs
    sample = b"Data2G 1.0"
    crc16_val = int.from_bytes(codes._with_crc(sample, 16, 0)[-2:], "big")
    crc24_val = int.from_bytes(codes._with_crc(sample, 24, 0)[-3:], "big")
    crc32_val = int.from_bytes(codes._with_crc(sample, 32, 0)[-4:], "big")
    crc6_val = int(modem.crc6(0x155))
    fh_sample = front.FloorHeader(mode=2, n_data=3, dup=True)
    fh_crc8 = int(front.crc8(fh_sample.bits()) @ (1 << np.arange(7, -1, -1)))

    # 2. Callsigns & Hashes
    c1, c2 = "W1AW", "K2XYZ-7"
    skey = arq_session.session_key(c1, c2, 0x42AF)
    gkey_default = kisslink.group_key("KISS 0")
    gkey_chat = kisslink.group_key("CHAT")

    # 3. Masks
    m_ctl = arq_phy.mask_value(arq_burst.ctl_mask(0, 0, skey))
    m_data_raw = arq_phy.mask_value(arq_burst.data_mask(0, 5, skey, comp=False, epoch=0))
    m_data_comp = arq_phy.mask_value(arq_burst.data_mask(1, 5, skey, comp=True, epoch=3))
    m_conn = arq_phy.mask_value(arq_burst.COMPACT_CONNECT)
    m_bcast_data = arq_phy.mask_value(kisslink.data_start_mask(2, 1, gkey_chat))

    # 4. Scrambler
    scr0 = codes.scrambler(32, codes.scramble_seed(0)).tolist()
    scr3 = codes.scrambler(32, codes.scramble_seed(3)).tolist()

    # 5. Headers
    ofdm_hdr_w = modem.header_bits(5, 4, "w")  # submode 5 (qpsk-r1/5), n_cw=4
    fh_tones = front.floor_header_tones(fh_sample).tolist()
    nh_tones = front.narrow_header_tones(fh_sample).tolist()

    # 6. Representative Codewords (Polar, Binary QC-LDPC, GF(M) LDPC)
    cw_vectors = {}
    for sname in ("ack-4f", "qpsk-r1/5", "fsk16r25-ctl", "fsk16r25-r1/3", "sc24-4-r1/12", "sc5-16-r3/4"):
        spec = cpm.CTL["c16r25"] if sname == "fsk16r25-ctl" else arq_modes.MODES[sname]
        pb = codes.payload_bytes(spec)
        pay = bytes((i * 37 + 13) & 0xFF for i in range(pb))
        mask = m_ctl if "ctl" in sname or "ack" in sname else m_data_raw
        enc_rv0 = codes.encode(spec, pay, rv=0, crc_mask=mask, index=0)
        enc_rv1 = codes.encode(spec, pay, rv=1, crc_mask=mask, index=1)
        cw_vectors[sname] = {
            "payload_bytes": pb,
            "payload_hex": pay.hex(),
            "crc_mask_hex": f"0x{mask:08x}",
            "rv0_slot0_coded_hex": np.packbits(enc_rv0).tobytes().hex(),
            "rv1_slot1_coded_hex": np.packbits(enc_rv1).tobytes().hex(),
        }

    # A single-carrier burst of each band: two codewords of the payload above, so its symbols and audio can be checked
    sc_vectors = {}
    for sname in ("sc24-4-r1/12", "sc5-16-r3/4"):
        spec = SINGLE[sname]
        pay = bytes.fromhex(cw_vectors[sname]["payload_hex"])
        coded = np.stack([codes.encode(spec, pay, rv=0, crc_mask=m_data_raw, index=i) for i in range(2)])
        sym = singlecarrier.symbols(singlecarrier.spread(singlecarrier.repeat(coded, spec.copies), spec), spec)
        body = singlecarrier.modulate_coded(coded, spec, with_front=False)
        sc_vectors[sname] = {
            "payload_hex_both_codewords": pay.hex(),
            "crc_mask_hex": f"0x{m_data_raw:08x}",
            "header_value": singlecarrier.header_value(spec, 2),
            "n_symbols": len(sym),
            "first_symbols_re_im": [[round(float(z.real), 9), round(float(z.imag), 9)] for z in sym[:200]],
            "body_samples_with_leadout": len(body),
            "audio_first_600_samples": [round(float(v), 7) for v in body[:600]],
            "audio_full_scale_level": round(float(singlecarrier.full_level(spec)), 9),
        }

    # 7. ARQ Frames, Broadcast COBS, Deflate, Nods, Hands
    conn_bytes = arq_frames.Connect(
        version=1,
        caller="W1AW",
        callee="K2XYZ-7",
        nonce=0x42AF,
        cap=2,
        t_turn10=10,
        caps=arq_frames.CAP_NODS | arq_frames.CAP_NOFRONT,
        req=0,
    ).pack()
    conn_single = arq_frames.Connect(1, "W1AW", "K2XYZ-7", 0x42AF, 2, 10, arq_frames.CAP_NODS | arq_frames.CAP_NOFRONT
                                     | arq_frames.CAP_SINGLE, 0).pack()
    core_bytes = arq_frames.Core(
        ftype=arq_frames.ARQ,
        n_ctl=1,
        burst_seq=3,
        acted_on=2,
        cum=17,
        reply_lost=False,
        k=1,
        recommend=arq_modes.encode("w48-16qam-r1/2"),
        size_hint=2,
    ).pack()
    deflated = arq_frames.deflate(b"", b"CQ CQ CQ DE W1AW W1AW K\r\n" * 4)
    bcast_packed = kisslink.pack_frames([b"HELLO\x00WORLD", b"CMD2"], pb=16, cmds=[0, 2])
    nod_fam = arq_nod.family(skey, 1, 3, 2)
    hc_int = handcall.pack("W1AW", tag=0x5A, delay_s=3.0, channels=16, client=0x1234, wide=False)
    hc_syms = handcall.symbols(hc_int, "NORMAL").tolist()

    _write_json(
        DATA_DIR / "test_vectors.json",
        {
            "format": "Data2G 1.1 Golden Reference Test Vectors",
            "crc": {
                "ascii_input": "Data2G 1.0",
                "input_hex": sample.hex(),
                "crc16_ccitt_false_hex": f"0x{crc16_val:04x}",
                "crc24c_hex": f"0x{crc24_val:06x}",
                "crc32_zlib_hex": f"0x{crc32_val:08x}",
                "ofdm_crc6_of_0x155_hex": f"0x{crc6_val:02x}",
                "floor_crc8_of_mode2_ndata3_dup1_hex": f"0x{fh_crc8:02x}",
            },
            "callsigns_and_hashes": {
                "pack_call_6bit_W1AW_hex": arq_frames.pack_call(c1).hex(),
                "pack_call_6bit_K2XYZ_7_hex": arq_frames.pack_call(c2).hex(),
                "pack_call_b40_W1AW": arq_frames.pack_call_b40(c1),
                "pack_call_b40_K2XYZ_7": arq_frames.pack_call_b40(c2),
                "pack_pair_120bit_CHAT_W1AW_hex": kisslink.pack_pair("CHAT", c1).hex(),
                "handcall_28bit_W1AW": handcall.pack_call("W1AW"),
                "handcall_28bit_nonstandard_W1AW_P": handcall.pack_call("W1AW/P"),
                "session_key_W1AW_K2XYZ_7_0x42af_hex": f"0x{skey:04x}",
                "group_key_KISS_0_hex": f"0x{gkey_default:04x}",
                "group_key_CHAT_hex": f"0x{gkey_chat:04x}",
                "connect_hash_K2XYZ_7_6bit": config.connect_hash(c2, 6),
                "connect_hash_K2XYZ_7_5bit": config.connect_hash(c2, 5),
                "connect_hash_K2XYZ_7_3bit": config.connect_hash(c2, 3),
                "station_hash_W1AW_hex": f"0x{kisslink.station_hash(c1):04x}",
            },
            "crc_masks": {
                "compact_connect_mask_hex": f"0x{m_conn:08x}",
                "ctl_mask_dir0_idx0_skey_hex": f"0x{m_ctl:08x}",
                "data_mask_dir0_seq5_raw_ep0_hex": f"0x{m_data_raw:08x}",
                "data_mask_dir1_seq5_comp_ep3_hex": f"0x{m_data_comp:08x}",
                "bcast_data_start_mask_slot2_start1_CHAT_hex": f"0x{m_bcast_data:08x}",
            },
            "scrambler": {
                "slot0_seed": codes.scramble_seed(0),
                "slot0_first32_bits": scr0,
                "slot3_seed": codes.scramble_seed(3),
                "slot3_first32_bits": scr3,
            },
            "headers": {
                "ofdm_w_submode5_ncw4_coded192_hex": np.packbits(ofdm_hdr_w).tobytes().hex(),
                "floor_header_mode2_ndata3_dup1_tones24": fh_tones,
                "narrow_header_mode2_ndata3_dup1_tones32": nh_tones,
            },
            "encoded_codewords": cw_vectors,
            "single_carrier_bursts_2cw": sc_vectors,
            "arq_and_broadcast": {
                "connect_20B_hex": conn_bytes.hex(),
                # an ID frame's control stream before padding: core, T_ID, T_ID_SIDE (W1AW was called by K2XYZ-7)
                "id_frame_control_hex": arq_frames.Control(arq_frames.Core(ftype=arq_frames.SESSION), {
                    arq_frames.T_ID: arq_frames.pack_id(c1, 0x17E1),
                    arq_frames.T_ID_SIDE: arq_frames.pack_id_side(1, c2)}).pack(27)[0].hex(),
                "core_4B_hex": core_bytes.hex(),
                "connect_with_cap_single_20B_hex": conn_single.hex(),
                "deflate_with_zdict_hex": deflated.hex(),
                "bcast_pack_frames_16B_codewords_hex": [cw.hex() for cw in bcast_packed],
                "nod_family_skey_dir1_bn3_act2_seq0_tones64": nod_fam[0].tolist(),
                "nod_family_skey_dir1_bn3_act2_seq7_tones64": nod_fam[7].tolist(),
            },
            "hand_call": {
                "packed_63bit_int_hex": f"0x{hc_int:016x}",
                "normal_121_tones": hc_syms,
            },
            "cw_id": {
                "call_input": "W1AW-7",
                "id_text": cwid.id_text("W1AW-7"),
                "keying_runs_on_dots": [[bool(on), int(dots)] for on, dots in cwid.keying(cwid.id_text("W1AW-7"))],
            },
        },
    )


# ---------------------------------------------------------------------------
# 2. Publication-grade Vector PDF Figures
# ---------------------------------------------------------------------------


def _setup_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 9.0,
            "axes.titlesize": 9.5,
            "axes.labelsize": 9.0,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 8.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def plot_band_spectrum() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.8))

    # Shaded bandwidth caps around 1500 Hz
    for bw, alpha, lbl in ((2400, 0.06, "2400 Hz cap (300–2700 Hz)"), (1200, 0.09, "1200 Hz cap (900–2100 Hz)"), (500, 0.12, "500 Hz cap (1250–1750 Hz)")):
        ax.axvspan(1500 - bw / 2, 1500 + bw / 2, color="#4a6fa5", alpha=alpha, label=lbl)
    ax.axvline(1500, color="#333333", linestyle="--", linewidth=0.9, alpha=0.8)
    ax.text(1512, 13.0, "1500 Hz center / CW ID", fontsize=7.5, color="#333333", va="center")

    rows = [
        ("OFDM w48 (48 carriers, 50 Hz)", config.BANDS["w48"].freqs, "#1f77b4", "o", 2.8),
        ("OFDM w (24 carriers, 50 Hz)", config.BANDS["w"].freqs, "#2b5c8f", "o", 3.4),
        ("OFDM n10 (10 carriers, 50 Hz)", config.BANDS["n10"].freqs, "#008080", "o", 4.0),
        ("OFDM n4 (4 carriers, syncs on n10)", config.BANDS["n4"].freqs, "#2ca02c", "o", 4.5),
        ("Single carrier s24 (2133.3 Bd)", np.array([300.0, 2700.0]), "#8b2c6f", "|", 7.0),
        ("Single carrier s5 (444.4 Bd)", np.array([1250.0, 1750.0]), "#8b2c6f", "|", 7.0),
        ("CPM c32r62 (32 tones, 62.5 Hz)", cpm.GRIDS["c32r62"].f0 + np.arange(32) * 62.5, "#d95f02", "s", 3.0),
        ("CPM c16r25 / Floor Front C (16 tones, 25 Hz)", cpm.GRIDS["c16r25"].f0 + np.arange(16) * 25.0, "#e67e22", "s", 3.4),
        ("CPM c8r50 & c8w50 / Front F0..F7 (8 tones, 50 Hz)", cpm.GRIDS["c8r50"].f0 + np.arange(8) * 50.0, "#b22222", "D", 3.8),
        ("200 Hz Narrow Head N (7 tones, 25 Hz, +12.5 Hz)", front.FLOOR_GRID.f0 + 12.5 + np.arange(4, 11) * 25.0, "#7570b3", "^", 4.2),
    ]

    yticks = []
    ylabels = []
    for idx, (label, freqs, color, marker, ms) in enumerate(reversed(rows), start=1):
        y = idx * 1.18
        yticks.append(y)
        ylabels.append(label)
        ax.plot([freqs[0], freqs[-1]], [y, y], color=color, linewidth=1.6, alpha=0.55)
        ax.plot(freqs, np.full_like(freqs, y, dtype=float), linestyle="none", marker=marker, markersize=ms, color=color)
        ax.text(
            freqs[-1] + 22,
            y,
            f"{freqs[0]:g}–{freqs[-1]:g} Hz",
            va="center",
            fontsize=7.3,
            color="#222222",
        )

    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels, fontsize=7.8)
    ax.set_xlim(220, 3220)
    ax.set_ylim(0.4, 13.5)
    ax.set_xlabel("Audio Passband Frequency (Hz)")
    ax.set_title("Data2G 1.1 HF Audio Passband Allocation (FS = 8000 Hz)")
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, framealpha=0.95, fontsize=7.4)
    fig.savefig(FIG_DIR / "fig_band_spectrum.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_universal_fronts() -> None:
    fig = plt.figure(figsize=(7.2, 5.4))
    gs = fig.add_gridspec(3, 4, height_ratios=[1.0, 1.0, 1.15], hspace=0.52, wspace=0.32)

    titles = [
        "F0: OFDM w",
        "F1: OFDM n10 / n4",
        "F2: OFDM w48",
        "F3: CPM c32r62",
        "F4: Reserved",
        "F5: SC s24",
        "F6: SC s5",
        "F7: Reserved",
    ]
    USED = (0, 1, 2, 3, 5, 6)
    for i in range(8):
        ax = fig.add_subplot(gs[i // 4, i % 4])
        pat = front.FAMILY[i]
        mat = np.zeros((8, 16))
        for sym, t in enumerate(pat):
            mat[t, sym] = 1.0
        ax.imshow(mat, origin="lower", aspect="auto", cmap="Blues" if i in USED else "Greys", vmin=0, vmax=1.15)
        for sym, t in enumerate(pat):
            ax.text(sym, t, str(t), ha="center", va="center", fontsize=5.8, color="white", fontweight="bold")
        ax.set_title(titles[i], fontsize=8.0, pad=3, color="#111111" if i in USED else "#555555")
        ax.set_xticks([0, 5, 10, 15])
        ax.set_yticks([0, 3, 7])
        if i % 4 == 0:
            ax.set_ylabel("Tone (50 Hz)", fontsize=7.2)
        ax.tick_params(labelsize=6.8)

    # Bottom row: Floor C (16x16), Floor Mid C' (16x16), Narrow N (7x24 spanning 2 cols)
    ax_c = fig.add_subplot(gs[2, 0])
    mat_c = np.zeros((16, 16))
    for s, t in enumerate(front.FLOOR):
        mat_c[t, s] = 1.0
    ax_c.imshow(mat_c, origin="lower", aspect="auto", cmap="Oranges", vmin=0, vmax=1.15)
    for s, t in enumerate(front.FLOOR):
        ax_c.text(s, t, str(t), ha="center", va="center", fontsize=4.8, color="white", fontweight="bold")
    ax_c.set_title("C: Floor Front (0.64 s)", fontsize=7.8, pad=3)
    ax_c.set_xlabel("Symbol (40 ms)", fontsize=7.2)
    ax_c.set_ylabel("Tone (25 Hz)", fontsize=7.2)
    ax_c.set_xticks([0, 5, 10, 15])
    ax_c.set_yticks([0, 5, 10, 15])
    ax_c.tick_params(labelsize=6.8)

    ax_cm = fig.add_subplot(gs[2, 1])
    mat_cm = np.zeros((16, 16))
    for s, t in enumerate(front.FLOOR_MID):
        mat_cm[t, s] = 1.0
    ax_cm.imshow(mat_cm, origin="lower", aspect="auto", cmap="Oranges", vmin=0, vmax=1.15)
    for s, t in enumerate(front.FLOOR_MID):
        ax_cm.text(s, t, str(t), ha="center", va="center", fontsize=4.8, color="white", fontweight="bold")
    ax_cm.set_title("C': Mid Front (0.64 s)", fontsize=7.8, pad=3)
    ax_cm.set_xlabel("Symbol (40 ms)", fontsize=7.2)
    ax_cm.set_xticks([0, 5, 10, 15])
    ax_cm.set_yticks([0, 5, 10, 15])
    ax_cm.tick_params(labelsize=6.8)

    ax_n = fig.add_subplot(gs[2, 2:])
    mat_n = np.zeros((7, 24))
    for s, t in enumerate(front.NARROW):
        mat_n[t - front.NARROW_LO, s] = 1.0
    ax_n.imshow(mat_n, origin="lower", aspect="auto", cmap="Purples", vmin=0, vmax=1.15)
    for s, t in enumerate(front.NARROW):
        ax_n.text(s, t - front.NARROW_LO, str(t), ha="center", va="center", fontsize=5.8, color="white", fontweight="bold")
    ax_n.set_title("N: Reserved 200 Hz Front (24 syms, +12.5 Hz)", fontsize=7.8, pad=3)
    ax_n.set_xlabel("Symbol (40 ms)", fontsize=7.2)
    ax_n.set_yticks(range(7))
    ax_n.set_yticklabels([str(t) for t in range(4, 11)])
    ax_n.set_xticks(range(0, 24, 4))
    ax_n.tick_params(labelsize=6.8)

    fig.suptitle("Universal Front Time–Frequency Tone Patterns", fontsize=10.0, y=0.99)
    fig.savefig(FIG_DIR / "fig_universal_fronts.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_scattered_pilots() -> None:
    fig = plt.figure(figsize=(7.2, 4.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[2.5, 1.0, 0.75], wspace=0.30)

    # Panel A: Wide band w (nc=24): Data frames 0, 1, header-copy frame at kc=2, Data frame 2 (air frame 3), closing pilot
    # codes: 0 = data cell, 1 = pilot cell, 2 = header QPSK symbol, 3 = conj(pilot)
    cmap = matplotlib.colors.ListedColormap(["#eef3f8", "#1f77b4", "#f39c12", "#8e44ad"])
    norm = matplotlib.colors.BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap.N)

    nc_w = 24
    # 4 frames (df0, df1, copy_frame, df2) * 6 syms + 1 closing pilot = 25 symbols
    grid_w = np.zeros((nc_w, 25), dtype=int)
    for air_f in (0, 1, 3):
        P, _, _ = modem.sc_frame_cells(nc_w, air_f)
        for p in P:
            sym, k = divmod(int(p), nc_w)
            grid_w[k, air_f * 6 + sym] = 1
    # Air frame 2 = header copy frame: sym 0 = conj(pilot), syms 1..4 = header QPSK, sym 5 = conj(pilot)
    grid_w[:, 12] = 3
    grid_w[:, 13:17] = 2
    grid_w[:, 17] = 3
    # Symbol 24 = closing pilot
    grid_w[:, 24] = 1

    ax0 = fig.add_subplot(gs[0, 0])
    ax0.imshow(grid_w, origin="lower", aspect="auto", cmap=cmap, norm=norm)
    for boundary in (5.5, 11.5, 17.5, 23.5):
        ax0.axvline(boundary, color="#222222", linewidth=0.9)
    ax0.set_xticks([2.5, 8.5, 14.5, 20.5, 24])
    ax0.set_xticklabels(["DF 0\n(comb 0)", "DF 1\n(comb 1)", "Hdr Copy\n(air f=2)", "DF 2\n(comb 0)", "Close"], fontsize=6.8)
    ax0.set_yticks(range(0, 24, 3))
    ax0.set_ylabel("Carrier Index k (0..23 on w; 0..47 on w48)")
    ax0.set_xlabel("OFDM Symbol Index (24 ms/sym)")
    ax0.set_title("(a) Wide Comb (w / w48, K=3)", fontsize=8.8)

    # Panel B: n10 (nc=10, 1 frame = 6 syms, stride 37 mod 60)
    nc_10 = 10
    grid_10 = np.zeros((nc_10, 6), dtype=int)
    P10, _, _ = modem.sc_frame_cells(nc_10, 0)
    for p in P10:
        s, k = divmod(int(p), nc_10)
        grid_10[k, s] = 1
    ax1 = fig.add_subplot(gs[0, 1])
    ax1.imshow(grid_10, origin="lower", aspect="auto", cmap=cmap, norm=norm)
    for k in range(nc_10):
        for s in range(6):
            if grid_10[k, s] == 1:
                ax1.text(s, k, "P", ha="center", va="center", color="white", fontsize=6.8, fontweight="bold")
    ax1.set_xticks(range(6))
    ax1.set_yticks(range(10))
    ax1.set_xlabel("Frame Symbol (0..5)")
    ax1.set_ylabel("Carrier k (0..9)")
    ax1.set_title("(b) n10 Gold (g=37)", fontsize=8.8)

    # Panel C: n4 (nc=4, 1 frame = 6 syms, stride 17 mod 24)
    nc_4 = 4
    grid_4 = np.zeros((nc_4, 6), dtype=int)
    P4, _, _ = modem.sc_frame_cells(nc_4, 0)
    for p in P4:
        s, k = divmod(int(p), nc_4)
        grid_4[k, s] = 1
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.imshow(grid_4, origin="lower", aspect="auto", cmap=cmap, norm=norm)
    for k in range(nc_4):
        for s in range(6):
            if grid_4[k, s] == 1:
                ax2.text(s, k, "P", ha="center", va="center", color="white", fontsize=7.5, fontweight="bold")
    ax2.set_xticks(range(6))
    ax2.set_yticks(range(4))
    ax2.set_xlabel("Frame Sym (0..5)")
    ax2.set_ylabel("Carrier k (0..3)")
    ax2.set_title("(c) n4 Gold (g=17)", fontsize=8.8)

    patches = [
        mpatches.Patch(color="#eef3f8", ec="#999999", label="Data cell (5 nc / frame)"),
        mpatches.Patch(color="#1f77b4", label="Pilot cell (b.pilot[k])"),
        mpatches.Patch(color="#f39c12", label="Header copy QPSK (4 syms)"),
        mpatches.Patch(color="#8e44ad", label="Copy open/close (conj(pilot))"),
    ]
    fig.legend(handles=patches, loc="lower center", ncol=4, fontsize=7.3, bbox_to_anchor=(0.5, -0.10))
    fig.suptitle("HF OFDM 6-Symbol Scattered-Pilot Frame Layouts (1/6 Pilot Density)", fontsize=10.0, y=0.99)
    fig.savefig(FIG_DIR / "fig_scattered_pilots.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_constellations_gray() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.4))
    theta = np.linspace(0, 2 * np.pi, 256)

    # Panel 1: Gray QPSK
    qpsk = constellation.load("gray-qam4")
    ax1.plot(np.cos(theta), np.sin(theta), "--", color="#aaaaaa", linewidth=0.8, label="|x| = 1")
    ax1.axhline(0, color="#cccccc", linewidth=0.7)
    ax1.axvline(0, color="#cccccc", linewidth=0.7)
    ax1.scatter(qpsk.real, qpsk.imag, s=48, color="#1f77b4", zorder=4)
    for idx, pt in enumerate(qpsk):
        bstr = format(idx, "02b")
        off_y = 0.14 if pt.imag > 0 else -0.20
        ax1.text(pt.real, pt.imag + off_y, f"{idx} ({bstr})", ha="center", va="center", fontsize=8.2, fontweight="bold")
    ax1.set_xlim(-1.45, 1.45)
    ax1.set_ylim(-1.45, 1.45)
    ax1.set_aspect("equal")
    ax1.set_xlabel("In-Phase (I)")
    ax1.set_ylabel("Quadrature (Q)")
    ax1.set_title("(a) gray-qam4 (QPSK, m = 2)")

    # Panel 2: Gray 16-QAM + ACE cones/rays
    qam16 = constellation.load("gray-qam16")
    dirs16 = constellation.ace_dirs("gray-qam16")
    ax2.plot(np.cos(theta), np.sin(theta), "--", color="#aaaaaa", linewidth=0.8)
    ax2.axhline(0, color="#cccccc", linewidth=0.7)
    ax2.axvline(0, color="#cccccc", linewidth=0.7)

    for idx, pt in enumerate(qam16):
        d0, d1 = dirs16[idx, 0], dirs16[idx, 1]
        is_corner = abs(d0) > 0 and abs(d1) > 0
        is_edge = (abs(d0) > 0) ^ (abs(d1) > 0)
        if is_corner:
            rect = mpatches.Rectangle(
                (pt.real, pt.imag),
                0.38 * d0.real,
                0.38 * d1.imag,
                color="#2ca02c",
                alpha=0.14,
                zorder=1,
            )
            ax2.add_patch(rect)
        for d in (d0, d1):
            if abs(d) > 0:
                ax2.annotate(
                    "",
                    xy=(pt.real + 0.34 * d.real, pt.imag + 0.34 * d.imag),
                    xytext=(pt.real, pt.imag),
                    arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.0),
                    zorder=2,
                )
        color = "#d95f02" if not (is_corner or is_edge) else "#1f77b4"
        ax2.scatter([pt.real], [pt.imag], s=32, color=color, zorder=4)
        bstr = format(idx, "04b")
        ax2.text(pt.real, pt.imag - 0.145, bstr, ha="center", va="top", fontsize=6.7, family="monospace")

    ax2.set_xlim(-1.55, 1.55)
    ax2.set_ylim(-1.55, 1.55)
    ax2.set_aspect("equal")
    ax2.set_xlabel("In-Phase (I)")
    ax2.set_ylabel("Quadrature (Q)")
    ax2.set_title("(b) gray-qam16 (m = 4) with ACE Regions")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_constellations_gray.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_constellations_learned() -> None:
    names = [
        ("c64-w48-r12", "64-Point Learned (r = 1/2)"),
        ("c64-w48-r712", "64-Point Learned (r = 7/12)"),
        ("c64-w48-r23", "64-Point Learned (r = 2/3)"),
        ("c64-w48-r34", "64-Point Learned (r = 3/4)"),
        ("c256-w48-r58", "256-Point Learned (r = 5/8)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.9))
    theta = np.linspace(0, 2 * np.pi, 256)

    for ax, (name, title) in zip(axes.flat[:5], names):
        pts = constellation.load(name)
        m = constellation.bits_per_symbol(pts)
        ax.plot(np.cos(theta), np.sin(theta), "--", color="#bbbbbb", linewidth=0.8)
        ax.axhline(0, color="#dddddd", linewidth=0.6)
        ax.axvline(0, color="#dddddd", linewidth=0.6)
        # Color by top 2 label bits (4 groups) to reveal learned bit-partition geometry
        top2 = np.arange(len(pts)) >> (m - 2)
        palette = ["#1f77b4", "#d95f02", "#2ca02c", "#7570b3"]
        for g in range(4):
            sel = top2 == g
            ax.scatter(
                pts[sel].real,
                pts[sel].imag,
                s=13 if m == 6 else 6.5,
                color=palette[g],
                alpha=0.88,
                label=f"b0b1={g:02b}",
                zorder=3,
            )
        if m == 6:
            for idx, pt in enumerate(pts):
                ax.text(pt.real, pt.imag + 0.055, f"{idx:02d}", fontsize=4.6, ha="center", va="bottom", color="#222222")
        lim = 1.85 if m == 6 else 2.05
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.set_title(f"{name}\n{title}", fontsize=8.0)
        ax.tick_params(labelsize=7.0)

    # 6th panel: Radial amplitude distribution & legend
    ax6 = axes.flat[5]
    for name, color in zip(
        ("c64-w48-r12", "c64-w48-r34", "c256-w48-r58", "gray-qam16"),
        ("#1f77b4", "#2ca02c", "#7570b3", "#888888"),
    ):
        pts = constellation.load(name)
        radii = np.sort(np.abs(pts))
        cdf = (np.arange(len(radii)) + 1) / len(radii)
        ax6.step(radii, cdf, where="post", label=name, color=color, linewidth=1.3)
    ax6.axvline(1.0, color="#aaaaaa", linestyle="--", linewidth=0.8)
    ax6.set_xlabel("Point Magnitude |x|")
    ax6.set_ylabel("Empirical CDF")
    ax6.set_title("Radial Magnitude Profile\n(Unit Mean Power)", fontsize=8.0)
    ax6.legend(fontsize=6.7, loc="lower right")
    ax6.grid(linestyle=":", alpha=0.5)
    ax6.tick_params(labelsize=7.0)

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        ["MSBs 00", "MSBs 01", "MSBs 10", "MSBs 11"],
        loc="lower center",
        ncol=4,
        fontsize=7.5,
        bbox_to_anchor=(0.35, -0.02),
    )
    fig.suptitle("Clipper-Optimized Learned 64-Point and 256-Point Constellations", fontsize=10.0, y=0.99)
    fig.tight_layout(rect=[0, 0.03, 1, 0.96])
    fig.savefig(FIG_DIR / "fig_constellations_learned.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_constellations_single() -> None:
    names = ("c8-psk", "c16-sc-r23", "c16-sc-r34", "c32-sc-r34", "c64-sc-r34", "c256-sc-r34", "c256-sc-r56")
    fig, axes = plt.subplots(2, 4, figsize=(9.4, 4.9))
    palette = ["#1f77b4", "#d95f02", "#2ca02c", "#7570b3"]
    for ax, name in zip(axes.flat, names):
        pts = constellation.load(name)
        m = constellation.bits_per_symbol(pts)
        for g in range(4):
            sel = np.arange(len(pts)) >> (m - 2) == g
            ax.scatter(pts[sel].real, pts[sel].imag, s=13 if m < 8 else 4, color=palette[g], label=f"b0b1={g:02b}", zorder=3)
        for i, p in enumerate(pts if m < 8 else ()):  # (256 numbers would not be readable)
            ax.text(p.real, p.imag + 0.05, str(i), fontsize=5.6 if m < 6 else 4.4, ha="center", va="bottom", color="#222222")
        ax.set_xlim(-1.7, 1.7)
        ax.set_ylim(-1.7, 1.7)
        ax.set_aspect("equal")
        ax.set_title(name, fontsize=8.0)
        ax.tick_params(labelsize=7.0)
    axes.flat[7].axis("off")
    axes.flat[7].legend(*axes.flat[0].get_legend_handles_labels(), loc="center", fontsize=8.0, title="Two first label bits")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_constellations_single.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_cell_rotate() -> None:
    n_cw, nc, n_sym, m = 6, 10, 12, 2
    # Label each codeword j's symbols with j
    dummy = np.broadcast_to(np.arange(n_cw, dtype=int)[None, :, None], (1, n_cw, (n_sym * nc // n_cw) * m)).copy()
    plain = dummy.reshape(n_cw, -1, m).swapaxes(0, 1).reshape(n_sym, nc, m)[:, :, 0]
    rot = codes.spread(dummy, m, group=0, nc=nc)[0].reshape(n_sym, nc, m)[:, :, 0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.3), sharey=True)
    cmap = plt.get_cmap("tab10", n_cw)

    for ax, mat, title in (
        (ax1, plain.T, "(a) Plain Round-Robin (No Rotation)\nEach codeword sees only 5 of 10 carriers"),
        (ax2, rot.T, "(b) Data2G 1.0 CELL_ROTATE (gcd(6, 10) = 2)\nEvery codeword visits all 10 carriers equally"),
    ):
        ax.imshow(mat, origin="lower", aspect="auto", cmap=cmap, vmin=-0.5, vmax=n_cw - 0.5)
        for t in range(n_sym):
            for k in range(nc):
                ax.text(t, k, str(mat[k, t]), ha="center", va="center", color="white", fontsize=7.0, fontweight="bold")
        ax.set_xlabel("OFDM Data Symbol Index t (0..11)")
        ax.set_xticks(range(n_sym))
        ax.set_yticks(range(nc))
        ax.set_title(title, fontsize=8.3)

    ax1.set_ylabel("Carrier Index k (0..9 on n10)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_cell_rotate.pdf")
    plt.close(fig)


def plot_hand_channels() -> None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.2, 4.0), sharex=True)

    for bw, alpha in ((2400, 0.06), (1200, 0.09), (500, 0.13)):
        for ax in (ax1, ax2):
            ax.axvspan(1500 - bw / 2, 1500 + bw / 2, color="#4a6fa5", alpha=alpha)
            ax.axvline(1500, color="#444444", linestyle="--", linewidth=0.8)

    # Panel 1: 40 Narrow Hand channels
    for c in range(hand.NARROW.n_channels):
        fc = hand.channel_freq(c, hand.NARROW)
        g = hand.grid(fc, hand.NARROW)
        lo, hi = g.f0, g.f0 + 7 * g.rate
        color = "#1f77b4" if c < 8 else ("#008080" if c < 20 else "#5c768d")
        y = 1.0 + (c % 2) * 0.42
        ax1.add_patch(mpatches.Rectangle((lo, y - 0.14), hi - lo, 0.28, color=color, alpha=0.82))
        ax1.text((lo + hi) / 2, y, str(c), ha="center", va="center", color="white", fontsize=5.6, fontweight="bold")

    ax1.set_ylim(0.55, 1.85)
    ax1.set_yticks([1.0, 1.42])
    ax1.set_yticklabels(["Even c\n(<1500 Hz)", "Odd c\n(>1500 Hz)"], fontsize=7.5)
    ax1.set_title(
        "Narrow Hand: 40 Channels (60 Hz Pitch, 8-FSK @ 6.25 Hz, 10.56 s) — Ch 0..7 (500 Hz), 0..19 (1200 Hz), 0..39 (2400 Hz)",
        fontsize=7.7,
    )

    # Panel 2: 20 Wide Hand channels
    for c in range(hand.WIDE.n_channels):
        fc = hand.channel_freq(c, hand.WIDE)
        g = hand.grid(fc, hand.WIDE)
        lo, hi = g.f0, g.f0 + 7 * g.rate
        color = "#d95f02" if c < 4 else ("#e67e22" if c < 10 else "#b87333")
        y = 1.0 + (c % 2) * 0.42
        ax2.add_patch(mpatches.Rectangle((lo, y - 0.14), hi - lo, 0.28, color=color, alpha=0.85))
        ax2.text((lo + hi) / 2, y, f"W{c}", ha="center", va="center", color="white", fontsize=6.4, fontweight="bold")

    ax2.set_ylim(0.55, 1.85)
    ax2.set_yticks([1.0, 1.42])
    ax2.set_yticklabels(["Even c\n(<1500 Hz)", "Odd c\n(>1500 Hz)"], fontsize=7.5)
    ax2.set_xlim(250, 2750)
    ax2.set_xlabel("Audio Passband Frequency (Hz)")
    ax2.set_title(
        "Wide Hand: 20 Channels (120 Hz Pitch, 8-FSK @ 12.5 Hz, 10.56 s) — Ch 0..3 (500 Hz), 0..9 (1200 Hz), 0..19 (2400 Hz)",
        fontsize=7.7,
    )

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_hand_channels.pdf", bbox_inches="tight")
    plt.close(fig)


def write_manifest() -> None:
    files = []
    for p in sorted(DATA_DIR.iterdir()):
        if p.name == "manifest.json" or not p.is_file():
            continue
        files.append(
            {
                "filename": p.name,
                "bytes": p.stat().st_size,
                "sha256": _sha256(p),
            }
        )
    _write_json(
        DATA_DIR / "manifest.json",
        {
            "specification": "Data2G 1.1 Wire Protocol Specification",
            "reference_release": RELEASE,
            "profile": config.PROFILE,
            "phy_protocol_version": config.PROTOCOL_VERSION,
            "arq_major_version": arq_session.VERSION,
            "broadcast_version": kisslink.VERSION,
            "floor_header_version": front.VERSION,
            "files": files,
        },
    )


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    export_ofdm_header_codes()
    export_floor_and_cpm_headers()
    export_constellations()
    export_clip_and_levels()
    export_ldpc_shifts()
    export_gf_codes()
    export_submode_formats()
    export_single_carrier()
    export_hand_formats()
    export_zdict()
    export_test_vectors()
    write_manifest()

    _setup_plot_style()
    plot_band_spectrum()
    plot_universal_fronts()
    plot_scattered_pilots()
    plot_constellations_gray()
    plot_constellations_learned()
    plot_constellations_single()
    plot_cell_rotate()
    plot_hand_channels()

    print(f"Exported {len(list(DATA_DIR.iterdir()))} data files to {DATA_DIR}")
    print(f"Exported {len(list(FIG_DIR.iterdir()))} vector figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
