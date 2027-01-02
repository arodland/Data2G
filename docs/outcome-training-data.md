# Outcome-model training data

Every dataset in the current training mix: how it was made, what steered it,
and why it is there, so a future retrain can rebuild or extend the mix.

**Archive.** `runs/` is gitignored (but for a few inputs and the `*.sh`
drivers) and worktrees get deleted (v10's 2900
sessions and 83,000 offline samples went with `outcome-capacity`). Copies of
every file below, with `MANIFEST.sha256` (sha256, rows), are in the main
checkout's `runs/outcome-data/`. Keep it outside any worktree.

**Common to all.** `DATA2G_PEP_REF_DB=5` (noise against each burst's peak).
`session_data.py` and `outcome_data.py` with `--first` seeds as listed, so a
re-run with the same code, model and seeds reproduces the rows. Sessions that
record the link history or energy inputs need the shifter in Python: set
`DATA2G_OUTCOME_MODEL` (then `tools/with_native.py` leaves the shifter
unsubstituted) and pass `DATA2G_LOGIT_OFFSETS` explicitly.

## Before a retrain: triage

`scripts/retrain_triage.py` (#487) says whether a receiver change moved any
outcomes, and where, before anything is trained. It scores the previous
receiver's rows and the changed one's with the same model and flags the bins
(mode family x snr_est x spread_est) whose residual moved by 0.03 and 3 SE,
SEs between sessions. It reads unsteered rows only (`explored`, and the
offline sets): steered rows move with the steering model, receiver or no. No
bin flagged: no retrain. It does not check whether the readings (snr_est,
spread_est) themselves moved: that needs paired sets.

## Session sets

Rows: one per burst a receiver had a measurement for (`session_data.py`
docstring). "Steering" is the model whose recommendations the sessions
followed; exploration is `session_data.EXPLORE` (0.2) unless noted.

"Every channel kind" is `outcome_data.KINDS` at the set's commit. From #259
it adds the on-air presets `mpa` (0.25 Hz, 2 ms) and `mpl` (0.3 Hz, 3.5 ms)
at 0.1 each beside awgn 0.15, mpg 0.2, mpp 0.2, mpd 0.15 and random 0.3
(normalised: 1/12 of sessions each). Sets made before it have neither, and
the same `--first` seeds draw other kinds after it.

| file | generator (sessions, `--first`) | kind | steering | code | why |
|---|---|---|---|---|---|
| `session_data_v11.csv` | `session_data --sessions 2900 --first 700000` (`runs/v11_round.sh`) | regular: -8..22 dB drifting, every channel kind, 300 s, cap 500 Hz 1/4 | v10, no logit offsets, `DATA2G_BIAS_FIX=1` | f8d8e0c | v12's own sessions |
| `session_data_slow.csv` | `--slow --sessions 800 --first 900000` (`runs/v12_round.sh`) | sustained -8..0 dB, MPG 70% else 0.05-0.3 Hz, 600 s | v11b, offset w48-16qam-r1/2 -1.0, bias fix | 05c4b40 | MPG -4 (v12's supplement) |
| `session_data_ir_clean.csv` | `with_native session_data --sessions 2900 --first 3000000` (`runs/interference_round.sh`, interference-sim) | regular | v12 as installed (C++ shifter), offset w48-16qam-r1/2 -1.0 | 1b6f2d1 | clean arm A of the interference rounds |
| `session_data_ir_clean_slow.csv` | `--slow --sessions 800 --first 3100000` (same) | slow | same | 1b6f2d1 | |
| `session_data_ir_clean_high.csv` | `--high --sessions 1200 --first 3200000` (same) | +10..+30 dB drifting, fading only | same | 1b6f2d1 | high-SNR fading (cpmc lost 13-22% there) |
| `session_data_n10p.csv` | `--sessions 2900 --first 3400000` (`runs/n10p_round.sh`) | regular; records link history + energy | v12 + n10 extension (`runs/outcome_n10ext.npz` = 2def7a1's model), offsets w48-16qam-r1/2 -1.0, n10-256l-r3/4 -0.5, Python shifter | 8ab5379 | the n10 modes in sessions; energy inputs |
| `session_data_n10p_slow.csv` | `--slow --sessions 800 --first 3500000` (same) | slow | same | 8ab5379 | |
| `session_data_n10p_high.csv` | `--high --sessions 1200 --first 3600000` (same) | high | same | 8ab5379 | |
| `session_data_n10p_awgnhigh.csv` | `--high --kinds awgn --sessions 400 --first 3700000` (`runs/n10p2_round.sh`) | +10..+30 dB AWGN | same | bea359f | `--high` has no AWGN: with energy, AWGN +15 lost 10% |
| `session_data_n10p_fastlow.csv` | `--fastlow --sessions 1200 --first 3800000` (`runs/n10f_round.sh`) | sustained -8..+6 dB on MPP/MPD/random 1-3 Hz, 600 s; exploration 0.35, 70% of it at modes up to 2.5x faster than the pick | same | 55162be | the faster modes' failure edges at MPD 0 and MPP -8 |
| `session_data_e2.csv` | `--sessions 2900 --first 5000000` (`runs/e2_round.sh`) | regular; energy as the engine measures it (NoiseProfile.span_snr_db against PHY.peak_db) | v12 + n10 extension gated with n10qf (`codes_data/outcome_predictor{,_gate}.npz`, 0.5 Hz / 12 dB), offsets as the n10p sets, Python shifter | 570cf8a | the engine-measured energy inputs |
| `session_data_e2_slow.csv` | `--slow --sessions 800 --first 5100000` (same) | slow | same | 570cf8a | |
| `session_data_e2_high.csv` | `--high --sessions 1200 --first 5200000` (same) | high | same | 570cf8a | |
| `session_data_e2_awgnhigh.csv` | `--high --kinds awgn --sessions 400 --first 5300000` (same) | high AWGN | same | 570cf8a | |
| `session_data_e2_fastlow.csv` | `--fastlow --sessions 1200 --first 5400000` (same) | fastlow | same | 570cf8a | |
| `session_data_cp.csv` | `--sessions 2900 --first 6000000` (`runs/cp_round.sh`) | regular; control padding pinned (`phy.PIN_CUTS`) | n10pe gated with n10qf, CPM floor, offsets w48-16qam-r1/2 -1.0, n10-256l-r3/4 -0.5, Python shifter | 7e54f2d | the pinned receiver in sessions |
| `session_data_cp_slow.csv` | `--slow --sessions 800 --first 6100000` (same) | slow, pinned | same | 7e54f2d | |
| `session_data_cp_high.csv` | `--high --sessions 1200 --first 6200000` (same) | high, pinned | same | 7e54f2d | |
| `session_data_cp_awgnhigh.csv` | `--high --kinds awgn --sessions 400 --first 6300000` (same) | high AWGN, pinned | same | 7e54f2d | |
| `session_data_cp_fastlow.csv` | `--fastlow --sessions 1200 --first 6400000` (same) | fastlow, pinned | same | 7e54f2d | |

| `session_data_gt.csv` | `--explore-faster --sessions 2900 --first 7000000` (`runs/gt_round.sh`) | regular; FASTLOW's exploration on every kind (`--explore-faster`) | n10pe gated with n10qf, CPM floor, offsets w48-16qam-r1/2 -1.0, n10-256l-r3/4 -0.5, Python shifter | 8340bbf (PR #91's noise-gated receiver) | the fast region's model (gtp) |
| `session_data_gt_slow.csv` | `--slow --explore-faster --sessions 800 --first 7100000` (same) | slow | same | 8340bbf | |
| `session_data_gt_high.csv` | `--high --explore-faster --sessions 1200 --first 7200000` (same) | high | same | 8340bbf | |
| `session_data_gt_awgnhigh.csv` | `--high --kinds awgn --explore-faster --sessions 400 --first 7300000` (same) | high AWGN | same | 8340bbf | |
| `session_data_gt_fastlow.csv` | `--fastlow --explore-faster --sessions 1200 --first 7400000` (same) | fastlow | same | 8340bbf | |
| `session_data_gs.csv` | `--sessions 2900 --first 10000000` (`runs/gs_round.sh`), `DATA2G_SPREAD_CARRY=1` | regular; a defaulted spread_est carries the peer's last measured one; no `--explore-faster` | the 512x3 student (PR #93), offsets as shipped, Python shifter | 3f50fe9 | the installed CNP's data |
| `session_data_gs_slow.csv` | `--slow --sessions 800 --first 10100000` (same) | slow | same | 3f50fe9 | |
| `session_data_gs_high.csv` | `--high --sessions 1200 --first 10200000` (same) | high | same | 3f50fe9 | |
| `session_data_gs_awgnhigh.csv` | `--high --kinds awgn --sessions 400 --first 10300000` (same) | high AWGN | same | 3f50fe9 | |
| `session_data_gs_fastlow.csv` | `--fastlow --sessions 1200 --first 10400000` (same) | fastlow | same | 3f50fe9 | |
| `session_data_cor.csv` | `--sessions 2900 --first 13000000` (`runs/cor_round.sh`), `DATA2G_SPREAD_CARRY=1` | regular | the installed CNP (cnpd), offsets as shipped, Python shifter | 12d1235 (#126: CPM acquisition gates + GF(M) code, protocol 14) | CPM outcomes on the new CPM receiver |
| `session_data_cor_slow.csv` | `--slow --sessions 800 --first 13100000` (same) | slow | same | 12d1235 | |
| `session_data_cor_high.csv` | `--high --sessions 1200 --first 13200000` (same) | high | same | 12d1235 | |
| `session_data_cor_awgnhigh.csv` | `--high --kinds awgn --sessions 400 --first 13300000` (same) | high AWGN | same | 12d1235 | |
| `session_data_cor_fastlow.csv` | `--fastlow --sessions 1200 --first 13400000` (same) | fastlow | same | 12d1235 | |
| `session_data_cor_floor.csv` | `--floor --sessions 1500 --first 13500000` (same) | sustained -19..-4 dB, every kind, 600 s; while the CPM floor holds, exploration picks CPM modes only | same | 8bc4f5d (12d1235 + `--floor`) | the CPM floor cells (-18..-9 dB), which the other kinds reach 0.5% of the time |
| `session_data_pri.csv` | `--sessions 2900 --first 14000000` (`runs/pri_round.sh`), `DATA2G_SPREAD_CARRY=1` | regular | the installed CNP (cordf), offsets as shipped, Python shifter | 96bcf2c (#135: primed control retries, primed connect frames, CPM expected-slot lock) | outcomes under primed reception |
| `session_data_pri_slow.csv` | `--slow --sessions 800 --first 14100000` (same) | slow | same | 96bcf2c | |
| `session_data_pri_high.csv` | `--high --sessions 1200 --first 14200000` (same) | high | same | 96bcf2c | |
| `session_data_pri_awgnhigh.csv` | `--high --kinds awgn --sessions 400 --first 14300000` (same) | high AWGN | same | 96bcf2c | |
| `session_data_pri_fastlow.csv` | `--fastlow --sessions 1200 --first 14400000` (same) | fastlow | same | 96bcf2c | |
| `session_data_pri_floor.csv` | `--floor --sessions 3000 --first 14500000` (same) | floor (doubled: priming acts there) | same | 96bcf2c | the floor with primed reception |
| `session_data_cohm.csv` | `--sessions 2900 --first 15000000` (`runs/cohm/cohm_round.sh`), `DATA2G_SPREAD_CARRY=1` | regular | the installed CNP (cordf), offsets as shipped, Python shifter | 6b4ac87 (#172: coherent CPM detection, coherent lock on every grid, slot-order DD passes) | outcomes on the coherent CPM receiver |
| `session_data_cohm_slow.csv` | `--slow --sessions 800 --first 15100000` (same) | slow | same | 6b4ac87 | |
| `session_data_cohm_high.csv` | `--high --sessions 1200 --first 15200000` (same) | high | same | 6b4ac87 | |
| `session_data_cohm_awgnhigh.csv` | `--high --kinds awgn --sessions 400 --first 15300000` (same) | high AWGN | same | 6b4ac87 | |
| `session_data_cohm_fastlow.csv` | `--fastlow --sessions 1200 --first 15400000` (same) | fastlow | same | 6b4ac87 | |
| `session_data_cohm_floor.csv` | `--floor --sessions 3000 --first 15500000` (same) | floor | same | 6b4ac87 | the floor on the coherent receiver |
| `session_data_sev.csv` | `with_native session_data --severe --sessions 2000 --first 16000000` (`runs/sev_round.sh`), `DATA2G_SPREAD_CARRY=1` | ITU-R F.1487 severe profiles (`hfchannel.ITU_PRESETS`) half the time, else Doppler 2-30 Hz and delay 0-8 ms; SNR and drift as regular, 300 s | the installed CNP (cohc4), offsets as shipped, Python shifter | ade53f7 (master ad37335 + ITU presets) | OFDM fails past ~3 Hz (one pilot row per 144 ms) while CPM decodes; no other set shows it (sevle12, not shipped) |
| `session_data_spr.csv` | `--sessions 2900 --first 17000000` (`runs/spr_round.sh`), `DATA2G_SPREAD_CARRY=1` | regular | the installed CNP (cohc4), offsets as shipped, Python shifter | abdbef3 (lag-fit CPM spread_est, `cpm.spread`; cohc4 never saw it, so its CPM-measured steering is off-distribution) | superseded by spr3: AWGN read 12 Hz on CPM (fixed 13a509f), GF decode in float32 (#243) |
| `session_data_spr_slow.csv` | `--slow --sessions 800 --first 17100000` (same) | slow | same | abdbef3 | |
| `session_data_spr_high.csv` | `--high --sessions 1200 --first 17200000` (same) | high | same | abdbef3 | |
| `session_data_spr_awgnhigh.csv` | `--high --kinds awgn --sessions 400 --first 17300000` (same) | high AWGN | same | abdbef3 | |
| `session_data_spr_fastlow.csv` | `--fastlow --sessions 1200 --first 17400000` (same) | fastlow | same | abdbef3 | |
| `session_data_spr_floor.csv` | `--floor --sessions 3000 --first 17500000` (same) | floor | same | abdbef3 | |
| `session_data_spr_sev.csv` | `--severe --sessions 2000 --first 17700000` (same) | severe | same | abdbef3 | |
| `session_data_spr3.csv` | as `session_data_spr.csv` (same seeds), `O=runs/spr3 runs/spr_round.sh` | regular | cohc4, offsets as shipped, Python shifter | 4af9731 (13a509f: no fading reads 0.0; + #243: native GF check update in double) | supersedes the spr sets: those read AWGN as 12 Hz on CPM and decoded GF in float32 |
| `session_data_spr3_slow.csv` | `--slow`, as spr (same) | slow | same | 4af9731 | |
| `session_data_spr3_high.csv` | `--high`, as spr (same) | high | same | 4af9731 | |
| `session_data_spr3_awgnhigh.csv` | `--high --kinds awgn`, as spr (same) | high AWGN | same | 4af9731 | |
| `session_data_spr3_fastlow.csv` | `--fastlow`, as spr (same) | fastlow | same | 4af9731 | |
| `session_data_spr3_floor.csv` | `--floor`, as spr (same) | floor | same | 4af9731 | |
| `session_data_spr3_sev.csv` | `--severe`, as spr (same) | severe | same | 4af9731 | |
| `session_data_spr4.csv` | as spr3 (same seeds), `O=runs/spr4 runs/spr_round.sh` | regular | cohc4, offsets as shipped, Python shifter | 9f2314e (+ robust control mode by measured spread: polls on fast fading in fsk8r50-r1/3, so the peer's spread is measured on c8r50) | the spr5 students' non-severe sets |
| `session_data_spr4_slow.csv` | `--slow`, as spr3 | slow | same | 9f2314e | |
| `session_data_spr4_high.csv` | `--high`, as spr3 | high | same | 9f2314e | |
| `session_data_spr4_awgnhigh.csv` | `--high --kinds awgn`, as spr3 | high AWGN | same | 9f2314e | |
| `session_data_spr4_fastlow.csv` | `--fastlow`, as spr3 | fastlow | same | 9f2314e | |
| `session_data_spr4_floor.csv` | `--floor`, as spr3 | floor | same | 9f2314e | |
| `session_data_spr5_sev.csv` | `--severe`, as spr3 (`runs/spr5_chain.sh`) | severe | same | 54f4c62 (+ #244: Doppler spill in the CPM tone metric; fsk16r25 locks on 30 Hz) | the spr5 students' severe set (the fix changes nothing else measurable, so spr4's other sets stand) |
| `session_data_next.csv` | `with_native session_data --agc --sessions 2900 --first 19000000` (`runs/next_retrain/next_round.sh`), `DATA2G_SPREAD_CARRY=1` | regular + AGC (#257) | `steer_next.npz` (sprs46f redescribed with zero-shot rows for `fsk8w50-r1/3`, `fsk8w50-r1/2`, `fsk32r62-r2/3`), offsets as shipped, Python shifter | 4d210db (`next` post-#306/#307/#337/#341/#343: scattered pilots, c8w50, fsk32r62-r2/3, flat rec table, pending header) | full retrain on `next` (8 bands, 53 modes; 137,246 rows) |
| `session_data_next_slow.csv` | `--slow --agc --sessions 800 --first 19100000` (same) | slow + AGC | same | 4d210db | 70,176 rows |
| `session_data_next_high.csv` | `--high --agc --sessions 1200 --first 19200000` (same) | high + AGC | same | 4d210db | 58,621 rows |
| `session_data_next_awgnhigh.csv` | `--high --kinds awgn --agc --sessions 400 --first 19300000` (same) | high AWGN + AGC | same | 4d210db | 19,453 rows |
| `session_data_next_fastlow.csv` | `--fastlow --agc --sessions 1200 --first 19400000` (same) | fastlow + AGC | same | 4d210db | 120,891 rows |
| `session_data_next_floor.csv` | `--floor --agc --sessions 3000 --first 19500000` (same) | floor + AGC | same | 4d210db | 161,059 rows |
| `session_data_next_sev.csv` | `--severe --agc --sessions 2000 --first 19700000` (same) | severe + AGC | same | 4d210db | 68,712 rows |
| `session_data_next_short.csv` | `--short --agc --sessions 800 --first 19800000` (same) | short chat/winlink + AGC (#261) | same | 4d210db | 31,167 rows |
| `session_data_front.csv` | `with_native session_data --agc --sessions 2900 --first 21000000` (`runs/front_retrain/front_round.sh`), `DATA2G_SPREAD_CARRY=1` | regular + AGC | `steer_front.npz` (nextd_lcb025, as installed on `next`), offsets as shipped, Python shifter | 5fb2f41 (`front-impl`: the universal front #375 on by default, CAP_NOFRONT sessions) | retrain under the front (130,822 rows) |
| `session_data_front_slow.csv` | `--slow --agc --sessions 800 --first 21100000` (same) | slow + AGC | same | 5fb2f41 | 67,521 rows |
| `session_data_front_high.csv` | `--high --agc --sessions 1200 --first 21200000` (same) | high + AGC | same | 5fb2f41 | 55,938 rows |
| `session_data_front_awgnhigh.csv` | `--high --kinds awgn --agc --sessions 400 --first 21300000` (same) | high AWGN + AGC | same | 5fb2f41 | 18,659 rows |
| `session_data_front_fastlow.csv` | `--fastlow --agc --sessions 1200 --first 21400000` (same) | fastlow + AGC | same | 5fb2f41 | 114,695 rows |
| `session_data_front_floor.csv` | `--floor --agc --sessions 3000 --first 21500000` (same) | floor + AGC | same | 5fb2f41 | 160,185 rows |
| `session_data_front_sev.csv` | `--severe --agc --sessions 2000 --first 21700000` (same) | severe + AGC | same | 5fb2f41 | 69,210 rows |
| `session_data_front_short.csv` | `--short --agc --sessions 800 --first 21800000` (same) | short chat/winlink + AGC | same | 5fb2f41 | 30,786 rows |
| `session_data_r427.csv` | `with_native session_data --agc --sessions 2900 --first 25000000` (`runs/r427/r427_round.sh`), `DATA2G_SPREAD_CARRY=1` | regular + AGC | `steer_r427.npz` (fronts_lcb05, as installed), offsets as shipped, Python shifter | f0794c9 (master 65ef62d: the CPM Slepian estimator #366, scattered pilots' padded support #381; + #427: spread_est past 12 Hz on CPM, past 4 Hz on OFDM) | the fast region's model (#368; 130,357 rows) |
| `session_data_r427_slow.csv` | `--slow --agc --sessions 800 --first 25100000` (same) | slow + AGC | same | f0794c9 | 66,017 rows |
| `session_data_r427_high.csv` | `--high --agc --sessions 1200 --first 25200000` (same) | high + AGC | same | f0794c9 | 55,787 rows |
| `session_data_r427_awgnhigh.csv` | `--high --kinds awgn --agc --sessions 400 --first 25300000` (same) | high AWGN + AGC | same | f0794c9 | 18,675 rows |
| `session_data_r427_fastlow.csv` | `--fastlow --agc --sessions 1200 --first 25400000` (same) | fastlow + AGC | same | f0794c9 | 114,486 rows |
| `session_data_r427_floor.csv` | `--floor --agc --sessions 3000 --first 25500000` (same) | floor + AGC | same | f0794c9 | 156,974 rows |
| `session_data_r427_sev.csv` | `--severe --agc --sessions 2000 --first 25700000` (same) | severe + AGC | same | f0794c9 | 70,046 rows |
| `session_data_r427_short.csv` | `--short --agc --sessions 800 --first 25800000` (same) | short chat/winlink + AGC | same | f0794c9 | 30,945 rows |
| `session_data_ace565.csv` | `with_native session_data --agc --cells awgn:8,awgn:12,awgn:15,awgn:18,mpg:10,mpg:14,mpg:18,mpg:22,mpp:15,mpp:20,mpd:15,mpd:20 --sessions 1200 --first 27400000` (`runs/retrain565/`) | targeted `w48` 16/64-QAM cells + AGC, 600 s | `r4s_lcb05` as installed, native shifter | 614910f (#565 / PR #570: per-symbol baseband Voronoi ACE on all 8 `w48` 16/64-QAM modes) | re-calibrate `headroom` input and upgraded `w48` ACE modes (111,906 rows; 27401000+ held out) |

**Sizing `--short`.** A 100-session pilot (seeds 18000000-18000099, 2.6 min on 4 workers, peak RSS 0.3 GB) gave
37.5 rows per session, 38% of them in that cell: median 4 frames measured and 1.05 s per burst (on air 4 and 1.05 s;
the bulk sets 24 frames, 4.84 s), 47% ack replies (on air 58%). 800 sessions (as `--slow`) add ~30,000 rows to the
spr4/spr5 sessions' 647,668 and lift the cell from 4.1% to ~5.6% of session rows: added to the pile, not weighted
toward the recordings.

**Regret-targeted pilot (#487; `runs/pilot487/`, not in a shipped model).** `session_data_pilot.csv`:
`--agc --cells hilat-d:20,hilat-d:10,awgn:-14,lowlat-d:20,lowlat-d:0,lowlat-d:10 --members runs/r427/r427le12.npz
--sessions 1200 --first 27000000` (`pilot_data.sh`; Python modem and shifter, PEP 5, steered by the installed
model as shipped, commit e944a20), 70,800 rows, 62 min on 12 workers. The cells are the six where
`scripts/retrain_regret.py` put the r427 members' regret highest (5-18% of goodput; every other judge cell under
5%). 40% of recommendations come from a drawn member (`explored=2`). The 12 r427 members continued on the r427
mix plus sessions 27000000-27000999 (`cnp_outcome --labels --init`, lr 2e-4, 15 epochs; `pilot_train.sh`). On
the 200 held-out sessions the ensemble's loss fell 0.836 to 0.649 and regret fell in every cell (hilat-d +20
18.5 to 8.8%, lowlat-d 0 4.5 to 1.1%). Ensemble against ensemble at LCB 0.5, whole model, no routing
(`pilot_judge.sh`, seeds 12000-12011 and 13000-13023): lowlat-d 0 +14.7% / +14.9% (SE 2.0, +17 bps), lowlat-d
+10 +8.3% / +5.6% (SE 5-7), lowlat-d +20 +5.0% / -1.7% (SE 5-8), hilat-d +20 -3.6% / -4.1% and +10 -1.3% /
-4.4% (5 bps of 130), awgn -14 -2.6% / +0.7%; controls mpp -8, mpd +10, awgn 0 within 0.7%, mpg 0 +1.7% / +2.6%.
Control (`session_data_ctl.csv`, `ctl_data.sh`: the same command and seeds without `--members`, 71,692 rows;
`ctl_train.sh`): the same result. Against r427le12 on seeds 13000-13023 lowlat-d 0 +14.7%, lowlat-d +10 +5.5%,
hilat-d -3.3% / -3.5%; the member-drawn arm against it within 1 SE on every cell (mean -0.4%), and held-out
regret the same (hilat-d +20 7.8% for 8.8%). Member-drawn picks bought nothing over uniform exploration, so
`--members` was removed after e944a20; the rows at the cells are what mattered.
The member-drawn ensemble as the whole model against the installed routed one, all 36 judge cells
(`all_judge.sh`, seeds 14000-14011): mean +0.2%; hilat-m +20 +10.2%, nvis-d +10/+20 +6.6%/+4.6%, lowlat-d 0
+6.5%, mpp -12 +9.7%; behind at hilat-m 0 -14.8% (SE 9.2), awgn -8 -8.1% (SE 3.3), mpd 0/+5 -4.2%/-5.0%,
mpg 0 -2.9%; the rest within 3%. At LCB 1.0 for 0.5 (seeds 13000-13023): hilat-d and lowlat-d 0 unchanged.
Round 2 (`r2_all.sh`, commit c0e90b1, native): `session_data_r2.csv`, `--agc --cells
hilat-m:0,awgn:-8,mpd:0,mpd:5,mpg:0 --sessions 1200 --first 27100000`, 103,558 rows, 11 min on 12 workers,
the installed model steering as shipped. The pilot members continued on the r427 mix plus the pilot, control and
round-2 rows (sessions x1000+ of each held out): r2le12. r2s_lcb05: the installed main model's weights (`--init`),
distilled from r2le12 at LCB 0.5, 20 epochs at lr 2e-4 (within 0.0046 of the teacher). r2s_lcb05 as the whole
model, no routing, against the installed model as shipped, 36 cells, seeds 15000-15011 / 16000-16011: mean
+0.6% / +1.0%. Both sets: lowlat-d 0 +13.2% / +17.8%, mpg +20 +2.2% / +3.9%, awgn +20 +1.7% / +1.7%, hilat-m
+20 +3.3% / +2.6%; mpp -12 -7.7% / -4.4% (5 and 3 bps of 70), mpp -6 -3.1% / -4.1% (5-6 bps), awgn +4 -1.2% /
-0.9%. The round's cells: awgn -8 -3.6% / -1.6% (from -8.1%), mpd 0 +0.3% / -3.6%, mpd +5 -0.2% / +2.5%, mpg 0
+0.4% / +3.1%, hilat-m 0 +3.8% / -3.1% (SE 8-10). No other cell moved the same way on both sets.

**#533 rounds (re-swept ladder thresholds; `runs/retrain533/`, not in a shipped model).** The descriptors carry
`mode_thresholds.json`, so the re-swept table (#533) reaches the model through a retrain. r3 (`run.sh`): r2l1..12
continued on round 2's mix with the new descriptors; they did not train (best validation = start, within 0.001),
and the student r3s_lcb05 judged +0.4% / +0.3% against master (seeds 18000+ / 19000+, 36 cells). r4 (`r4.sh`,
commit 995090f, native): `session_data_r4.csv`, `--agc --cells
awgn:-18,awgn:-14,mpp:-14,mpp:-12,mpd:-13,hilat-m:0,hilat-m:10 --sessions 1200 --first 27300000`, 68,228 rows,
68 min on 12 workers, the installed model steering as shipped (sessions 27301000+ held out). The members trained
(validation down 0 to 0.0065) and held-out regret fell (hilat-m 10 2.59 to 1.84%, mpd -13 1.63 to 1.13%; every
cell under 3.1% before), but the student r4s_lcb05 against master: +0.5% / -0.6% (seeds 20000+ / 21000+), no
cell 1.5% or more the same way on both sets. The table alone (#533, installed model) against master: +0.1% /
+0.1% and -0.1% / -0.1% on all four sets. r4s_lcb05 installed later as a flat baseline (the models list).

**Neural estimator round (#543, `runs/nnr1/round.sh`).** `--agc --estimators` (each station off, lite or full, a third
each; column `estimator`), `DATA2G_NEURAL_GUARD=0` (the nets' readings with no tone guard), `DATA2G_SPREAD_CARRY=1`,
`tools/with_native.py`, steered by r4s_lcb05 as installed, commit 16c471f of `nn-retrain` (#548 on #539, with #533 and
#535 merged). The last sixth of each set's seeds was held out.

| file | options (sessions, `--first`) | rows |
|---|---|---|
| `session_data_nn1_fast.csv` | `--cells` lowlat-d, hilat-m, nvis-d 0/10/20, hilat-d 10, mpd, mpp 0/10/20 (1600, 28000000) | 135,416 |
| `session_data_nn1_tone.csv` | `--cells` with `:carriers`: awgn, mpp 0/10/20, mpd 10, hilat-m 10 (800, 28100000) | 73,515 |
| `session_data_nn1.csv` | regular (1200, 28200000) | 54,551 |
| `session_data_nn1_sev.csv` | `--severe` (600, 28300000) | 22,313 |

**Fine-tuned lite round (#543, `runs/nnr2/round.sh`).** As the round above, with the fine-tuned lite installed and no
tone guard to switch off, steered by nn1s_lcb05 as installed, commit 89216ba of `nn-lite2` (on #551). Training also used
the four `session_data_nn1` sets without their lite stations' rows (old lite readings).

| file | options (sessions, `--first`) | rows |
|---|---|---|
| `session_data_nn2_fast.csv` | as `session_data_nn1_fast.csv` (1600, 28400000) | 137,703 |
| `session_data_nn2_tone.csv` | as `session_data_nn1_tone.csv` (800, 28500000) | 73,801 |
| `session_data_nn2.csv` | regular (1200, 28600000) | 54,480 |
| `session_data_nn2_sev.csv` | `--severe` (600, 28700000) | 22,244 |

**Retrained full round (#543, `runs/nnr3/round.sh`).** As the round above, with full retrained from scratch with lite's
inputs (k18), steered by nn2s_lcb05, commit 1068dd9 of `nn-full2` (on #552). Training also used the `session_data_nn2`
sets without their full stations and the `session_data_nn1` sets' off stations. The model trained on them (nn3s_lcb05)
was not installed: see nn2s_lcb05 below.

| file | options (sessions, `--first`) | rows |
|---|---|---|
| `session_data_nn3_fast.csv` | as `session_data_nn1_fast.csv` (1600, 28800000) | 137,516 |
| `session_data_nn3_tone.csv` | as `session_data_nn1_tone.csv` (800, 28900000) | 74,093 |
| `session_data_nn3.csv` | regular (1200, 29000000) | 54,378 |
| `session_data_nn3_sev.csv` | `--severe` (600, 29100000) | 22,183 |
**#609 rounds (the 2400 Hz single-carrier modes; `runs/sc_outcome/`, archived with the rest).** All with
`DATA2G_SINGLE_CARRIER=1`, `--agc`, 14 workers. Round 1 (`round1.sh`, commit 079797a) was steered by the installed
r4s_lcb05 for the old modes and by the stand-in for the new, half of it with no limit on the measured spread
(`--single-spread 99`, Python shifter; else 4 Hz, native), so the modes are seen where they fail. The stand-in and that
flag are gone since: rebuild them from that commit.

| file | command | the stand-in | rows |
|---|---|---|---:|
| `session_data_sc1_open_sev.csv` | `--severe --sessions 800 --first 28000000` | no spread limit | 27,166 |
| `session_data_sc1_open.csv` | `--sessions 700 --first 28100000` | no spread limit | 32,341 |
| `session_data_sc1.csv` | `--sessions 700 --first 28200000` | as shipped | 32,250 |
| `session_data_sc1_open_fastlow.csv` | `--fastlow --sessions 250 --first 28300000` | no spread limit | 24,301 |
| `session_data_sc1_fastlow.csv` | `--fastlow --sessions 250 --first 28350000` | as shipped | 23,867 |
| `session_data_sc1_open_high.csv` | `--high --sessions 250 --first 28400000` | no spread limit | 11,790 |
| `session_data_sc1_high.csv` | `--high --sessions 250 --first 28450000` | as shipped | 11,840 |
| `session_data_sc1_awgnhigh.csv` | `--high --kinds awgn --sessions 200 --first 28500000` | as shipped | 9,337 |
| `session_data_sc1_slow.csv` | `--slow --sessions 300 --first 28550000` | as shipped | 25,140 |
| `session_data_sc1_short.csv` | `--short --sessions 300 --first 28600000` | as shipped | 10,896 |
| `session_data_sc1_floor.csv` | `--floor --sessions 200 --first 28650000` | as shipped | 11,086 |
| `session_data_sc1_sev.csv` | `--severe --sessions 200 --first 28700000` | as shipped | 7,146 |

Rounds 2 to 4 (`round2.sh a` to `d`): 600 s sessions held at cells (`--cells`), each steered by the student before it
(`DATA2G_OUTCOME_MODEL`, Python shifter).

| file | command | steering | why | rows |
|---|---|---|---|---:|
| `session_data_sc2_loss.csv` | `--sessions 420 --first 28800000`, mpg -8, mpp -8, hilat-m 10/20, lowlat-d 10, awgn -8 | r1s | round 1's losses | 31,039 |
| `session_data_sc2_chat.csv` | `--short --sessions 280 --first 28820000`, nvis-d 8/14, mpg 8/14, mpp 8, mpd 8, awgn 8 | r1s | chat on nvis-d took the stand-in's 2.6 s a message to 5.3 s | 9,629 |
| `session_data_sc2_regret.csv` | `--sessions 500 --first 28840000`, hilat-d 10/20, hilat-m 0, lowlat-d 0/20, nvis-d 0/20, mpp -12/-6 | r1s | `retrain_regret`'s highest | 35,538 |
| `session_data_sc3_edge.csv` | `--sessions 420 --first 28860000`, mpg and mpp -8/-9/-10, mpd -9, awgn -10, lowlat-d 10 | r2s | the edge of sc24-4-r1/6 | 26,862 |
| `session_data_sc4_doppler.csv` | `--sessions 420 --first 28880000`, f5, f6, f8 (5, 6, 8 Hz, any delay) at 0/4/8/12/16 | r3s | 6 to 83 rows a mode at 5-7 Hz | 36,794 |

**Joint round (1.1.0, `runs/joint110/round2.sh`).** `with_native session_data --agc --estimators`, PEP 5, steered by j1s, on the
receiver with baseband ACE (#565), DAR (#566), the nets (#543) and single carrier (#609) merged, commit 7975f0b. Held at the
cells j1s lost. Round 1 took no new rows.

| File | Command | Rows |
|---|---|---|
| `session_data_j2_sc.csv` | `DATA2G_SINGLE_CARRIER=1`, `--sessions 540 --first 31000000 --cells` mpp:-9/-8/-7/-6, mpg:-8, hilat-m:15/20/22 | 43,973 |
| `session_data_j2_off.csv` | no single carrier, `--sessions 240 --first 31010000 --cells` awgn:9/10/11, hilat-m:20 | 22,726 |

**256-point single-carrier round (`sc24-256-*`, `sc5-256-*`; `runs/sc256/round1.sh`).** `with_native session_data --agc --estimators`,
PEP 5, `DATA2G_SINGLE_CARRIER=1`, on master c4928d1 with the modes added, steered by k3s with their rows added untrained.

| File | Command | Why | Rows |
|---|---|---|---:|
| `session_data_s6b_wide.csv` | `--caps 2 --explore-faster --sessions 600 --first 33100000 --cells` awgn:16..24/28, mpg:20..32, mpp:22..33, mpa:24/28, mpd, nvis-d:22/28 (`round1.sh`); stopped at 286 sessions | strong paths, faster modes tried on purpose | 30,024 |
| `session_data_s6b_500.csv` | `--caps 0 --explore-faster --sessions 360 --first 33200000 --cells` awgn:10..16/20, mpg:16..26, mpp:16..25, mpa:18/22, mpd:18/24, nvis-d:20; stopped at 158 | the same at 500 Hz | 16,265 |
| `session_data_s6a_whigh.csv` | `--caps 2 --high --sessions 300 --first 33300000` | | 14,539 |
| `session_data_s6a_high.csv` | `--caps 0,0,1 --high --sessions 300 --first 33400000` | the `s5` sets were made before #647, whose receiver lost some strong `sc5` bursts | 14,282 |
| `session_data_s6a.csv` | `--caps 0,0,1 --sessions 500 --first 33500000` | the same, the general draw | 23,410 |

Round 2 (`runs/sc256/round2.sh`), steered by k6s, held at the cells it gave up:

| File | Command | Rows |
|---|---|---:|
| `session_data_s7_wide.csv` | `--caps 2 --sessions 210 --first 33600000 --cells` mpg:22..27, mpp:24..27 | 20,305 |
| `session_data_s7_500.csv` | `--caps 0 --sessions 160 --first 33700000 --cells` mpg:-11..-6, mpp:-10/-8 | 12,343 |
| `session_data_s7_off.csv` | no single carrier, `--caps 2 --sessions 160 --first 33800000 --cells` lowlat-d:0..20 by 5, mpg:-4 | 13,409 |

**500 Hz single-carrier rounds (the `sc5` modes; `runs/sc500r/`, archived with the rest).** `with_native session_data --agc
--estimators`, PEP 5, `DATA2G_SINGLE_CARRIER=1`, on master 6baa6cc with the `sc5` port. `--caps 0,0,1`: 500 Hz two sessions in three,
1200 Hz the third.

| File | Command | Steering | Why | Rows |
|---|---|---|---|---:|
| `session_data_s5a.csv` | `--caps 0,0,1 --sessions 900 --first 32000000` | j2sx: j2s with the band and the modes added untrained (`cnp_outcome --extend`) | the general draw | 41,888 |
| `session_data_s5a_sev.csv` | `--caps 0,0,1 --severe --sessions 700 --first 32100000` | j2sx | | 24,674 |
| `session_data_s5a_high.csv` | `--caps 0,0,1 --high --sessions 350 --first 32200000` | j2sx | | 16,590 |
| `session_data_s5a_awgnhigh.csv` | `--caps 0,0,1 --high --kinds awgn --sessions 200 --first 32250000` | j2sx | | 9,314 |
| `session_data_s5a_slow.csv` | `--caps 0,0,1 --slow --sessions 300 --first 32300000` | j2sx | | 27,416 |
| `session_data_s5a_fastlow.csv` | `--caps 0,0,1 --fastlow --sessions 300 --first 32350000` | j2sx | | 30,263 |
| `session_data_s5a_floor.csv` | `--caps 0,0,1 --floor --sessions 200 --first 32400000` | j2sx | | 12,734 |
| `session_data_s5a_short.csv` | `--caps 0,0,1 --short --sessions 350 --first 32450000` | j2sx | | 13,211 |
| `session_data_s5b_500.csv` | `--caps 0 --sessions 740 --first 32600000 --cells` awgn:-18/-12/10/18/20/22/25, hilat-m:0/10/20, lowlat-d:0/10/20, hilat-d:10, mpp:-14/-12, mpd:-13, mpg:20 | k1s | the cells k1s lost | 53,011 |
| `session_data_s5b_1200.csv` | `--caps 1 --sessions 160 --first 32650000 --cells` mpg:-4, mpp:-14, lowlat-d:20, awgn:-18 | k1s | the same at 1200 Hz | 11,623 |
| `session_data_s5c_faster.csv` | `--caps 0 --explore-faster --sessions 420 --first 32700000 --cells` awgn:14..26 by 2, mpg:16/20/24/28, mpp:20/26/30 | k2s | on `sc5` the shifter never left for `n10-256l-r3/4`, which is faster there: 50 such rows in the rounds before, 1752 here | 41,956 |

**`sc5` readings round (`runs/gear/round1.sh`, archived with the rest).** `with_native session_data --agc --estimators`, PEP 5,
`DATA2G_SINGLE_CARRIER=1`, steered by k7s, on master 627ddb1 with `sc5`'s noise reading put right (commit 174db26's).

| File | Command | Rows |
|---|---|---:|
| `session_data_g1.csv` | `--caps 0,0,1 --sessions 800 --first 34000000` | 37,688 |
| `session_data_g1_cells.csv` | `--caps 0 --explore-faster --sessions 700 --first 34100000 --cells` awgn:10/14/18/22, mpg:12/20/26, mpp:4/8/12/20/26, mpd:0/4/8/12/20, nvis-d:5/10/20 | 71,773 |
| `session_data_g1_high.csv` | `--caps 0,0,1 --high --sessions 300 --first 34200000` | 14,214 |
| `session_data_g1_sev.csv` | `--caps 0,0,1 --severe --sessions 300 --first 34300000` | 11,116 |
| `session_data_g1_slow.csv` | `--caps 0,0,1 --slow --sessions 150 --first 34400000` | 13,851 |
| `session_data_g1_fastlow.csv` | `--caps 0,0,1 --fastlow --sessions 200 --first 34500000` | 20,195 |
| `session_data_g1_short.csv` | `--caps 0,0,1 --short --sessions 250 --first 34600000` | 9,247 |
| `session_data_g1_floor.csv` | `--caps 0,0,1 --floor --sessions 100 --first 34700000` | 6,548 |
| `session_data_g1_intf.csv` (not in g3s) | `--caps 2,2,0,1 --interference --sessions 700 --first 34800000` | 30,576 |
| `session_data_g1_intf_cells.csv` (not in g3s) | `--caps 2 --sessions 300 --first 34900000 --cells` awgn:10, mpg:4/10, mpp:4/10/18 with `:edge`, awgn:4, mpg:10/16, mpp:10 with `:mid` | 28,253 |

Older sets carry no link-history or energy columns: their rows read as "no
history" (the inputs' flag 0).

### Available, not yet in a set

- `--agc` (issues #257, #500): each station's receiver AGC drawn from
  `data2g.agc.draw()`, applied to every burst it hears with its noise
  (`phy_session.ContinuousChannel(agc=)`). Since #500 it models post-1990
  rigs: a peak detector on the 300-2700 Hz passband, attack 1-3 ms, knee
  -10..+25 dB against the idle in-band noise, no depth cap, FAST/MID/SLOW
  decay and hang; none 1/5 of the time. Sets made before #500 (every
  `+ AGC` set above) used the earlier model: a 10 ms power follower over the
  whole audio band, attack 5-50 ms, threshold 0-6 dB, depth 10-30 dB, none
  1/4. Its gain wobbled inside a burst (AWGN 16 dB: frame power sd 0.07 ->
  0.66 dB, `spread_est` 0.13 -> 0.9 Hz, first frame -2.5 dB); the #500
  model's FAST decay ripples less (0.20 dB, 0.46 Hz, -0.55 dB). Rows
  get an `agc` column (the receiving station's, empty for none). Off by
  default: without the flag nothing changes.
- The energy reading (`NoiseProfile.span_snr_db`) scales its floor by the
  out-of-band level's fall under the burst (#257). Without AGC it changes the
  sims' readings by little (see the PR); sets made before it carry the
  ungauged reading.

## Offline sets

`outcome_data.py`: one sample is a measured history plus 4 candidate bursts
sent at the same moment; one row per candidate.

| file | generator | steering | code | why |
|---|---|---|---|---|
| `outcome_data_n10top.csv` | `with_native outcome_data --cands n10-64l-r3/4,n10-256l-r3/4 --samples 8000 --first 3000000` (`runs/n10_top_data.sh`) | none (candidates fixed) | 2613567 | the two new 500 Hz modes, 0..36 dB |
| `outcome_data_general.csv` | `with_native outcome_data --samples 40000 --first 4000000` (`runs/n10p3_round.sh`) | none | 046f8be | stands in for v10's lost offline set: retrains without one lost 4-10% on MPD |
| `outcome_data_general_cp.csv` | `with_native outcome_data --samples 40000 --first 4000000` (`runs/cp_round.sh`) | none | 7e54f2d | the general set's seeds again, control padding pinned: only the decoder differs |
| `outcome_data_general_gt.csv` | `with_native outcome_data --samples 40000 --first 7500000` (`runs/gt_round.sh`) | none | 8340bbf | the general set on the noise-gated receiver, new seeds |
| `outcome_data_n10top_gt.csv` | `with_native outcome_data --cands n10-64l-r3/4,n10-256l-r3/4 --samples 8000 --first 7600000` (same) | none | 8340bbf | the two top n10 modes, likewise |
| `outcome_data_general_cor.csv` | `with_native outcome_data --samples 40000 --first 13600000` (`runs/cor_round.sh`) | none | 12d1235 | the general set on the #126 CPM receiver, new seeds |
| `outcome_data_general_pri.csv` | `with_native outcome_data --samples 40000 --first 14600000` (`runs/pri_round.sh`) | none | 96bcf2c | the general set on the #135 tree (no session, so nothing primed; the cor set's seeds no longer reproduce: snr_est and some labels moved since 12d1235) |
| `outcome_data_general_cohm.csv` | `with_native outcome_data --samples 40000 --first 15600000` (`runs/cohm/cohm_round.sh`) | none | 6b4ac87 | the general set on the coherent CPM receiver |
| `outcome_data_general_spr.csv` | `with_native outcome_data --samples 40000 --first 17600000` (`runs/spr_round.sh`) | none | abdbef3 | the general set on the lag-fit CPM spread_est |
| `outcome_data_general_spr3.csv` | as `outcome_data_general_spr.csv` (same seeds; `runs/spr3`) | none | 4af9731 | the general set on the fixed estimator and GF decoder |
| `outcome_data_general_spr4.csv` | as spr3 (same seeds; `runs/spr4`) | none | 9f2314e | the spr5 students' offline set |
| `outcome_data_general_next.csv` | `with_native outcome_data --samples 40000 --first 19600000` (`runs/next_retrain/next_round.sh`) | none | 4d210db | general offline set on `next` (scattered pilots + c8w50 + fsk32r62-r2/3; 158,936 rows) |
| `outcome_data_n10top_next.csv` | `with_native outcome_data --cands n10-64l-r3/4,n10-256l-r3/4 --samples 8000 --first 19900000` (same) | none | 4d210db | top n10 modes on scattered pilots (31,984 rows) |
| `outcome_data_general_front.csv` | `with_native outcome_data --samples 40000 --first 21600000` (`runs/front_retrain/front_round.sh`) | none | 991aa6f (its receive through the front, `receiver.receive_any`) | the general set under the universal front (159,264 rows) |
| `outcome_data_n10top_front.csv` | `with_native outcome_data --cands n10-64l-r3/4,n10-256l-r3/4 --samples 8000 --first 21900000` (same) | none | 991aa6f | top n10 modes under the front (31,992 rows) |
| `outcome_data_general_r427.csv` | `with_native outcome_data --samples 40000 --first 25600000` (`runs/r427/r427_round.sh`) | none | f0794c9 | the general set on the #427 tree (159,228 rows) |
| `outcome_data_n10top_r427.csv` | `with_native outcome_data --cands n10-64l-r3/4,n10-256l-r3/4 --samples 8000 --first 25900000` (same) | none | f0794c9 | top n10 modes on the #427 tree (31,988 rows) |

## Mixes

- **Shipped (v12 + n10 extension):** v12 as trained (v10's sessions and offline set, v11, slow;
  lost) plus output units for the n10 modes from `outcome_data_n10top.csv`
  (`train_outcome --extend`).
- **n10pf / n10qf** (`runs/n10f_round.sh`): the n10p sets, the older sets and both offline sets; n10pf with
  `--energy-inputs` (the sim's oracle energy, superseded). n10qf ships as the gate's model.
- **n10pe / n10qe** (`runs/e2_round.sh`): the e2 sets instead of the n10p ones, plus the general offline set, the
  older sets and `outcome_data_n10top.csv`; n10pe with `--energy-inputs` (engine-measured).
  Five bootstrap members, seeds 1-5, averaged.
- **cpe / cpo / cpn** (`runs/cp_round.sh`, `runs/cp_round2.sh`; not shipped): the cp sets in place of the e2
  ones. cpe and cpo with the older sets as n10pe (cpe with `outcome_data_general_cp.csv`, cpo with the
  original general set); cpn the cp sets, `outcome_data_general_cp.csv` and `outcome_data_n10top.csv` only.
  `--energy-inputs`, five members each. Against n10pe on the pinned receiver (`runs/cp_judge.sh`) all three
  traded cells: +4 to +9% at MPD 0 and MPP -4/0, losses at MPP -6, MPG +8 and high-SNR fading.
- **gtp / gtq** (`runs/gt_round.sh`): the gt sets only (no set from an older receiver), five members each;
  gtp `--energy-inputs`. As a pair against the shipped pair (`runs/gt_judge.sh`): MPD 0 +16%, MPP 0 +7%, but
  AWGN 0 -20%, AWGN +4 -12% (gtq's codeword head reads 0.83-0.95 where 1.00 decoded) and MPG -2..-4%. A second
  gtp on the same data (seeds 6-10, `runs/gt_var.sh`) moved mid/high-SNR cells by under 1%: the trades are the
  data's, not training noise. gtp ships as the fast region's model only (`predictor.FAST`, `runs/fast_judge.sh`).
- **h512d3 (installed; distilled):** one 512x3 tanh MLP trained on the router's (n10pe, n10qf gate, gtp fast
  region) dense outputs over every gt row (`scripts/distill_outcome.py`; no outcome labels). Smaller students
  fall behind on flat channels (64x2: AWGN +8 -31%; 256x3 close), so capacity, not data, limits a single
  model there. Level with the router on seeds 24-35 and 36-47 (`runs/distill_judge.sh`). Fine-tuning a
  student on the outcomes (`train_outcome --init`) found gains (256x3: MPG 0 +13%, AWGN 0 +6%) but brought
  back the labels' trades (AWGN +4 -7%, MPG +8 -4%): next, a fine-tune anchored to the teacher.
- **cnpd (installed; CNP):** `scripts/cnp_outcome.py`, an encoder of the conditions and a query head per mode
  descriptor (ladder thresholds, constellation, code rate, band, payload, frames; `descriptor()`) and burst
  length. Five CNPs trained on the outcomes (`--labels`, seeds 1-5) of the gs sets plus
  `outcome_data_general_gt.csv` and `outcome_data_n10top_gt.csv`; ensembled with LCB 0.5; qpsk-r1/5 -1.0 on
  fast fading under -2 dB (MPP -8, the CPM floor's edge); distilled into one CNP (`runs/cnpd_round.sh`).
  Against the 512x3 student on fresh seeds 132-143: mean +1.8% over 28 cells, AWGN 0 +8.2%, MPG 0 +13.9%; the
  MPP bottom -4..-6% (about 1 SE each). Why it held where label-trained MLPs traded cells: the spread carry
  (the 2.0 Hz default read as MPD), no `--explore-faster` (it cost AWGN 0/+4), and the shared query head
  (gsx, a 512x3 MLP on the same data, lost MPP -8 -16% and MPD +8 -5%).
- **corle8 / cordf (installed; CNP):** the CPM receiver of #125/#126 (`runs/cor_round.sh`). corle8: eight CNPs
  on the outcomes (`--labels`, seeds 1-8) of the cor sets, `outcome_data_general_cor.csv` and
  `outcome_data_n10top_gt.csv`. cordf: the installed cnpd's weights (`--init`), distilled 20 epochs at lr 2e-4
  on targets that are cnpd's own for the OFDM modes and, for the CPM modes, corle8 with LCB 0.5 where the
  row's snr_est is under -6 dB, cnpd's above -4 dB, ramped between (`--teacher-cpm`, `--cpm-below -4`).
  OFDM outputs stay within 0.001 of cnpd. The descriptors carry the GF code's re-measured ladder thresholds;
  the code type needs no field (every CPM mode is GF, is_cpm says it). Against cnpd on this tree
  (`runs/cor_judge.sh`, seeds 200-215 all cells, 300-331 and 400-431 edge and floor cells): AWGN -18/-16
  +69%/+187%, MPD -15/-13 +36%/+28%, MPP -14 +20%, AWGN -14 +15%; OFDM cells within 1%; MPP -6 -2.3%
  (+-0.9, 80 seeds). cord, the same without the -4 dB edge (ensemble CPM targets everywhere), lost MPP -6
  -3.6% on two seed sets.
- **pri (not shipped; cordf stays installed):** primed reception (#135, `runs/pri_round.sh`, `runs/pri_train.sh`,
  `runs/pri_judge.sh`; drivers and results in the main checkout's `runs/pri/`). Labels are as before:
  `burst_ok` is the blind control decode of a burst the receiver heard (the expected-slot lock included), the
  same thing a primed-only control reports to the live shifter (lost). prile12: twelve CNPs on the outcomes
  (`--labels`, seeds 1-12) of the pri sets, `outcome_data_general_pri.csv` and `outcome_data_n10top_gt.csv`.
  On held-out sessions cordf over-predicts P(usable) under snr_est -10 dB (c16r25 -16..-14 0.67 vs 0.50 observed,
  c8r50 -14..-12 0.43 vs 0.25, OFDM polar/ACK -14..-10 0.68 vs 0.64) and is within 0.03 above -8 dB; LDPC as
  before. Students from cordf (`--init`, cordf's targets elsewhere): prc8 (CPM below -10 ramped to -8), prp8 (the
  same plus the polar/ACK modes, `--teacher-polar`), prm8 (prc8 from the ensemble mean, LCB 0), prc12 (CPM below
  -14 ramped to -12). Against cordf on this tree (seeds 600-647, 24 floor and edge cells; 500-515 all cells): every
  student traded floor cells (awgn -18 +5-6% SE 1.4, mpp -14 -3..-12% SE 2-3, mpg -10 -1..-6%) and moved the 10, 25
  and 50 bps points by -0.10..+0.27 dB; chat at the floor cells level (prc12) or mixed (prc8). The more cautious
  floor predictions pick slower modes (c16r25 2-codeword bursts at mpp -14 for c8r50 5). The ACK-mode replies at
  mpd -9/-11 are unchanged in every arm.
- **cohm / cohc4 (installed; CNP):** the coherent CPM receiver (#172; `runs/cohm/cohm_round.sh`,
  `cohm_train.sh`, `cohm_judge.sh`; data, models and results in the main checkout's `runs/cohm/`). cohle12: twelve
  CNPs on the outcomes (`--labels`, seeds 1-12) of the cohm sets, `outcome_data_general_cohm.csv` and
  `outcome_data_n10top_gt.csv`. On these sessions cordf under-predicts c32r62 and c8r50 by 4-12 points of
  P(usable) from snr_est -12 to -2 dB (c8r50 -12..-10: 0.61 for 0.73 observed) and over-predicts c16r25 at
  -16..-12. Students from cordf (`--init`, cordf's targets for OFDM, within 0.0012), CPM targets cohle12 at LCB
  0.5: cohc4 under snr_est -6 ramped at -4 (cordf's recipe), cohc0 under -2 ramped at 0, cohca everywhere.
  Against cordf (`cohm_judge.sh`; seeds 500-515 all 49 cells, 600-647 28 floor and edge cells): every student
  awgn -18 +94% / +107% (45/0 seeds: fsk8r50-r1/2 4-5 codeword bursts where cordf sent fsk16r25 1-2), mpp -12 /
  -14 +4..+10%, mpd -13 +3%; OFDM and high cells within 0.7%. cohc0 and cohca lost mpp -6 -9% (SE 3.7) on the
  first set (the cord trap: CPM targets above -4 dB); cohc4 +3% / +0.9% there. Open: mpd -17 -22% (SE 11.5) /
  -8% (SE 7.8), mpp -16 +8% / -5%: noise-level at 7-14 bps.
- **nextle12 / nextd_lcb025 (installed on `next`; CNP):** full 8-band, 53-mode retrain on `next` (`runs/next_retrain/next_round.sh`,
  `next_judge.sh`, `next_confirm.sh`; 858,245 rows across the 8 `--agc` session sets including `--short` plus both
  offline sets, covering scattered pilots #337, `c8w50` #306, `fsk32r62-r2/3` #307, flat recommendation table #341,
  and pending headers #343). `nextle12`: twelve CNPs on the outcomes (`--labels`, seeds 1-12, 60 epochs; best val
  1.153-1.163, held-out test 1.183-1.198). `nextd_lcb025`: single 53-mode, 8-band CNP (`secs_col=28`, `desc` 25 dims)
  distilled 40 epochs from `nextle12` at `DATA2G_OUTCOME_LCB=0.25` (held-out mean `|dP|` 0.0023, max 0.0032). Against
  installed `sprs46f` on `next` (PEP 5, 24 seeds × 600 s per cell, `shift+cpm`):
  - Selection seeds `2000..2023` (36 cells, 2400 Hz cap): mean +20.90% (median +2.26%), 21 wins >1%, 4 dips <-1%
    (vs. `lcb05` +20.46% with 9 dips; `lcb025` eliminated `lcb05`'s dips at `awgn:4` -0.1%, `awgn:-18` +0.6%, `nvis-d:20` +0.7%).
  - Confirmation on untouched seeds `3000..3023` (36 cells, 2400 Hz cap): mean +20.21% (median +4.09%), 23 wins >1%:
    `lowlat-d` 0/10/20 +41%/+147%/+193%, `hilat-m` +9%/+59%/+98%, `hilat-d` +46%/+31%/+17%, `nvis-d:0` +12%,
    `mpd:20` +17%, `mpp:-6` +9%, `awgn:-14` +21%, `awgn:-8` +13%, `mpg:-8` +13%, `mpp:-8` +6%, `mpd:-13` +5%, `mpp:-14` +4.5%.
    Only dips >2 SE: `awgn:20` -2.7% (±0.4%) and `awgn:-18` -7.2% (±2.7%).
  - Confirmation on untouched seeds `4000..4023` (18 cells, 500 Hz cap): mean +1.44% (median +0.35%):
    `lowlat-d` 0/10 +12%/+16%, `hilat-d` +4%/+3%, `mpd:0` +10%, `awgn:10` +3%, `awgn:20` +0.5%.
- **frontle12 / fronts_lcb05 (installed on `front-impl`; CNP):** retrain under the universal front (#375;
  `runs/front_retrain/front_round.sh`, `front_after.sh`, `front_judge.sh`; 839,072 rows: the 8 `_front` session sets
  and both `_front` offline sets, the `next` round's kinds and counts on fresh seeds). `frontle12`: twelve CNPs on the
  outcomes (`--labels`, seeds 1-12, 60 epochs; best val 1.422-1.434, higher than `nextle12`'s because the
  nextd_lcb025 steering runs closer to each mode's edge: on the same 150 AWGN-high sessions and tree, w48 codewords
  failed 7.0% steered by it and 3.2% by `steer_next.npz`). `fronts_lcb05`: a student from nextd_lcb025's weights
  (`--init`, lr 2e-4, 20 epochs) on `frontle12`'s targets at `DATA2G_OUTCOME_LCB=0.5` (the user, 2026-11-30: as
  shipped before nextd). `frontd_lcb05`, the same targets distilled from scratch (40 epochs), judged alike and not
  shipped. Against nextd_lcb025, both under the front (PEP 5, 24 seeds x 600 s, 36 cells, `shift+cpm`):
  - Selection seeds `5000..5023`: mean +1.4%, 19 cells >+1%, 8 <-1% (`frontd_lcb05` +1.2%, 14 / 9).
  - Untouched seeds `6000..6023`: mean +2.4%, 14 cells >+1%, 8 <-1% (`frontd_lcb05` +2.4%, 19 / 6). On both sets:
    `awgn:-14` +20-22%, `hilat-d:20` +14-16%, `lowlat-d:0` +10-13%, `mpg:-8` +9-11%, `mpd:-13` +6%; dips `awgn:-8`
    -3..-4% (~4 SE), `mpg:-4` -5..-7% (~2 SE), `mpg:10` -3% (~3 SE); `lowlat-d:10/20` -16%/-12% then -4%/-5% (SE 5-9).
  - Codeword failure in usable bursts, as run: 10.0% on both sets against nextd_lcb025's 10.7% (low SNR 15% against
    17%, mpd 10-11% against 13.7%). nextd_lcb025 ran at 8.5% on `next` without the front (seeds 3000+).
- **r368 (not shipped):** the `front` round's recipe on master d4d2db5 (#366 Slepian, #381 padded support), seeds
  24.0M-24.9M (`runs/r368/`; 834,607 rows, not archived: superseded by r427). Against fronts_lcb05 (seeds 9000+,
  10000+, 36 cells): means +0.1..+0.5%, but every arm lost `hilat-d` +20 by 22-25%. At the 12 Hz `spread_est` CPM
  read on every channel past 10-15 Hz, it rated `w48-16qam-r1/3` 0.14-0.25 usable, where the data had 0 of 1,600
  codewords: #427.
- **r427le12 / r427s_lcb05 (the fast region's model until r2s_lcb05, #487):** r368's recipe on f0794c9 (+ #427), seeds
  25.0M-25.9M (`runs/r427/`; 834,607 rows: the 8 `_r427` session sets and both `_r427` offline sets).
  `r427le12`: twelve CNPs on the outcomes (`--labels`, seeds 1-12, 60 epochs; held-out test about 1.32).
  `r427s_lcb05`: a student from fronts_lcb05's weights (`--init`, lr 2e-4, 20 epochs) on `r427le12` at LCB 0.5.
  As a whole replacement (seeds 9000+ / 10000+, 24 x 600 s, PEP 5, 36 cells, against fronts_lcb05 on master) it
  still lost `hilat-d` +10/+20 by 23-25%. Too few rows read 20+ Hz on c32r62 (60 w48 rows), and c8r50/c16r25
  over-read 10-15 Hz channels as 20-40 Hz, where w48 decodes. It also lost `awgn` -8 (-8..-10%), `lowlat-d` 0
  (-12..-16%) and `mpp` -12 (-7%). It ships routed (`predictor.FAST`): a median `spread_est` of 6 Hz and up, every
  SNR, with `policy.FAST_OFDM_*` (OFDM data modes' P(usable) logit -4 at a median of 20 Hz and up). Same seeds:
  mean +2.2% / +1.5%; awgn, mpg, mpp, mpd and nvis-d cells within +-2% (awgn burst for burst); `hilat-m` 0 +17..23%,
  `lowlat-d` +10/+20 +15..46%; `lowlat-d` 0 -11..-15% (CPM reports no delay spread: `qpsk-r1/3` decodes at 3 ms,
  not at 6) and `hilat-d` +10/+20 -2..-6%. The rule baked into the student's targets (`--cond` on each row's own
  `spread_est`, `r427sc_lcb05`) lost `hilat-d` -14..-19%: #432. `r427d_lcb05`, distilled from scratch, judged
  alike and not shipped. Confirmed as shipped (native shifter, no study switches) against master 65ef62d on
  untouched seeds 11000..11023 (`runs/r427/confirm.sh`, `paired_confirm_s11000.txt`): mean +2.4% over the 36 cells;
  `hilat-m` 0 +28%, `lowlat-d` +10/+20 +25%/+43%, `nvis-d` 10 +3.4%; `lowlat-d` 0 -14% (2.4 SE), `hilat-d` +10/+20
  -1..-2%; every awgn, mpg, mpp, mpd and nvis-d cell else within +-1.1% (awgn burst for burst). The Python shifter
  gives the same numbers on those seeds. The judges before it ran with the old `DATA2G_LOGIT_OFFSETS`
  (w48-16qam-r1/2 -1.0, n10-256l-r3/4 -0.5) in both arms; the shipped default has none.
- **r2le12 / r2s_lcb05 (installed until r4s_lcb05; CNP, no fast region):** the regret-targeted rounds of #487 (the pilot
  paragraph under Session sets: `session_data_pilot`, `_ctl`, `_r2` on top of the r427 mix; `runs/pilot487/`).
  `r2le12`: r427le12's twelve members continued twice (`--labels --init`, lr 2e-4). `r2s_lcb05`: a student from
  fronts_lcb05's weights (`--init`, lr 2e-4, 20 epochs) on `r2le12` at LCB 0.5. It replaces both fronts_lcb05
  and the routed r427s_lcb05 (`outcome_predictor_fast.npz` removed; `policy.FAST_OFDM_*` stays). Installed
  (native shifter, no study switches; `runs/pilot487/install_judge.sh`, 36 cells, 12 x 600 s, PEP 5) against the
  routed pair: mean +1.2% on untouched seeds 17000+ (the pair through `DATA2G_OUTCOME_MODEL` / `_FAST`, Python
  shifter), +0.6% / +1.0% on 15000+ / 16000+ (the pair as shipped). `lowlat-d` 0 +12..+18% (14 to 20 bps of 118)
  on all three; `lowlat-d` 20 +8% / +3% / +14%. `mpp` -12 and -6, down 3 to 6 bps on 15000+ and 16000+, are -1.4%
  and -0.8% on 17000+. Largest losses on 17000+: `hilat-m` 10 -3.9% (SE 3.6), `mpg` -8 -2.9% (SE 3.3), `mpd` 0
  -1.9%. The installed arm's delivered rates equal the same model's through `DATA2G_OUTCOME_MODEL` (Python
  shifter) on 15000+ and 16000+. The FM profile's predictor holds the same weights and was not judged.
- **r4le12 / r4s_lcb05 (#533; CNP, no fast region; installed in 1.0):** the r4 round under Session sets (#533 rounds;
  `runs/retrain533/r4.sh`): r2le12's members continued (`--labels --init`, lr 2e-4, 15 epochs) on round 2's mix plus
  `session_data_r4` (current receiver, CPM floor cells and hilat-m 0/10), with descriptors from #533's re-swept
  `mode_thresholds.json`; a student from r2s_lcb05's weights at LCB 0.5 (20 epochs, lr 2e-4). Installed although
  flat, as the baseline for the next retrain: its descriptors and its members' newest rows are this receiver's.
  Against master (r2s_lcb05, the old table), 36 cells, 12 x 600 s, PEP 5, native: +0.5% (seeds 20000+), -0.6%
  (21000+); against #533 with r2s_lcb05: -0.0% (22000+, `confirm.sh`). Same sign on all three sets, all small:
  `mpd` 20 -13..-57 bps of ~3000, `lowlat-d` 20 -2..-15 of ~520, `mpg` 10 +9..+22 of ~1700. The FM profile's
  predictor holds the same weights and was not judged.
- **ace565le12 / ace565s_lcb05 (not in a release; CNP, no fast region):** retrain for #565 / PR #570
  (per-symbol baseband Voronoi ACE on all 8 `w48` 16/64-QAM modes, `runs/retrain565/`): `r4l1..12` continued
  (`--labels --init`, lr 2e-4, 15 epochs; held-out test 1.198-1.210) on `r4`'s mix plus `session_data_ace565_train.csv`
  (1000 sessions, 93,330 rows; 200 held out); student `ace565s_lcb05` from `r4s_lcb05`'s weights at LCB 0.5
  (20 epochs, lr 2e-4; held-out mean `|dP|` 0.0027 vs teacher). Against unretrained `tx-ace-565` and `master` on
  39 cells, 12 x 600 s, PEP 5, `shift+cpm`, untouched seeds 23000..23011: mean **+0.5%** vs unretrained
  (`awgn:15` +15.8% from 4033.5 to 4669.9 bps, `awgn:20` +1.7%, `mpd:20` +0.9%), mean **+0.2%** vs `master`
  (`awgn:20` +2.5%, `mpg:20` +2.0%, `mpp:20` +1.6%, `awgn:15` +0.4%, `mpd:20` +1.1%). The FM profile's predictor
  holds the same weights and was not judged.
- **nn1le12 / nn1s_lcb05 (installed until nn2s_lcb05; CNP, no fast region):** stations with the neural channel estimator (#543) beside
  those without, and the header fix (#539). `nn1le12`: r4le12's members continued (`--labels --init`, lr 2e-4, 15
  epochs; validation 1.27 to 1.22) on r4's mix plus the four `session_data_nn1` sets. `nn1s_lcb05`: a student from
  r4s_lcb05's weights at LCB 0.5 (20 epochs, lr 2e-4; mean |dP| 0.0028). Against r4s_lcb05 with the tone guard the
  nets then had (`runs/nnr1/judge.sh`; seeds 23000+ and 24000+, 12 x 600 s each, PEP 5, 36 clean cells and 8 with two
  +25 dB carriers), mean of the clean / carrier cells: off 0.0% / +3.8%, lite +0.6% / +5.7%, full +0.6% / +6.4%, the
  nets unguarded. With the guard lite +0.6% / +4.7%, full +0.5% / +6.5%, so the guard was removed; r4s_lcb05 without it
  lost 13-24% on awgn 10 and 20 dB with carriers. The readings alone serve off, lite and full: the model has no input
  for the setting. Same sign on both seed sets: awgn 0 and 10 dB with carriers up 9-22% at every setting (+13.3 / +9.5%
  at off). Down: full `hilat-m` 20 -5.9% (SE 2.2), off `lowlat-d` 20 -6.3% (2.5), off awgn 20 with carriers -3.5% (0.8),
  awgn 0 -1.8 to -2.1% (0.3-0.5; off and full). The FM profile's predictor holds the same weights and was not judged.
- **nn2le12 / nn2s_lcb05 (not in a release; CNP, no fast region):** the fine-tuned lite (#543). `nn2le12`: nn1le12's members
  continued (`--labels --init`, lr 2e-4, 15 epochs; validation 1.281 to 1.276) on nn1's mix, with the four
  `session_data_nn2` sets added and the `session_data_nn1` sets' lite stations dropped. `nn2s_lcb05`: a student from
  nn1s_lcb05's weights at LCB 0.5 (20 epochs, lr 2e-4; mean |dP| 0.0028). Judged as shipped (`runs/nnr2/judge.sh`,
  native): this branch against #551 (old lite, nn1s_lcb05), untouched seeds 27000+ and 27100+, 12 x 600 s each, PEP 5,
  36 clean cells, 8 with carriers and 10 under the 500 Hz cap. Mean of clean / carriers / 500 Hz: lite +0.05% / +1.8% /
  +7.7%, off +0.15% / +1.2% / -0.6%, full +0.20% / -0.2% / +4.8%. Up: lite at 500 Hz hilat-m 10 +40.7 +- 7.6%, 20
  +15.5 +- 4.2%, awgn 10 +11.3 +- 1.3%; awgn 4 +4.5..+6.6% at every setting. Down by 2 SE: off hilat-m 10 -3.6 +- 1.8%,
  off mpp 10 with carriers -1.2 +- 0.4%, lite awgn 0 -0.7 +- 0.3%, lite mpg 10 at 500 Hz -0.5 +- 0.2%. New lite against
  #551's off: clean +7.7%, carriers +7.4%, 500 Hz +40%, none down. The FM profile's predictor holds the same weights
  and was not judged.
- **nn3le12 / nn3s_lcb05 (not installed):** for full retrained with lite's inputs (#543). nn2le12's members continued on
  nn2's mix plus the four `session_data_nn3` sets (nn2's full stations and nn1's lite and full stations dropped); a
  student from nn2s_lcb05 at LCB 0.5 (validation 1.2857, held-out 1.2941, mean |dP| 0.0027). Against nn2s_lcb05 with the
  new full installed in both (`runs/nnr3/judge.sh`; seeds 27600+ and 27700+, 12 x 600 s each, PEP 5), mean of clean /
  carriers / 500 Hz: full +0.4 / +1.4 / +1.8%, lite +0.1 / +1.1 / -1.3%, off +0.7 / +1.1 / +0.3%. Down by 2 SE: awgn
  -18 -3.9% at every setting, lite at 500 Hz nvis-d 10 -3.2% and awgn 4 -2.2%, full at 500 Hz awgn 4 / 10 -1.2 / -1.3%.
  Mixed, so nn2s_lcb05 stays.
- **#609's r4le12 / r4s (not in a release; CNP, knows the `sc24` modes; `runs/sc_outcome/`, models archived in
  `runs/sc609/`):** #533's r4l1..12 and r4s_lcb05 extended (`cnp_outcome --extend --add single`: an `s24` band column
  that starts as w48's, and the modes' descriptors), then four rounds of `train.sh`, each on #533's mix plus the #609
  rounds' rows so far: members `--labels --init` (lr 2e-4, 15 epochs), a student from the last one's weights at LCB 0.5
  (20 epochs, lr 2e-4). Rounds 1 to 3 without `--gap-weight`; round 4 with 5.
  - Round 3 changed nothing: 8 of 12 members came out as they went in, no epoch beating the start on the overall
    validation loss, so 420 sessions at a failing edge were ignored. `--gap-weight` weighs the rows where the
    last round is off (mode, channel, SNR), whatever the mode, in the stopping score too. Use it before simulating more
    where rows exist; simulate where they don't (5-8 Hz, round 4).
  - Judged as `DATA2G_OUTCOME_MODEL`, 36 cells, 12 x 600 s, PEP 5, against no single carrier (r4s_lcb05 of #533). Switch
    on: +56.0% (seeds 30000+), +55.6% (31000+), +55.2% (32000+, untouched). Switch off: -0.1% on all three.
    `mpp` -8 -7.0% (SE 1.9) and `mpg` -8 -5.0% (2.4) over 60 seeds with the switch on; the table is in docs/arq.md §8.
    The FM profile's predictor holds the same weights and was not judged.
- **ms1 (installed; `runs/gear/student_ms.sh`):** g3s's rows and teachers (g2le12 on the rows `sc5` read, or read the burst
  before, k7le12 on the rest), its head giving each logit's mean and standard deviation over the members
  (`cnp_outcome --sigma --rest`), started from g3s, 20 epochs. The LCB is taken at the query (`predictor.QUERY_LCB` 0.5,
  `DATA2G_OUTCOME_LCB` another) and not trained in.
  - Against the teachers on held-out rows: mean |dP| 0.0036 at k 0, 0.0039 at 0.5, 0.0056 at 1, 0.0109 at 2; where P is
    0.05 to 0.95, R2 0.81 of the log deviations (median 0.57).
  - Against g3s (seeds 84000+ and 85000+, 24 x 600 s a cell): -0.07% (SE 0.16) over 81 cells; 2400 Hz -0.20% (0.26) of 37,
    500 Hz +0.03% (0.29) of 26. mpd 0 at 2400 Hz -4.0% (1.7), and -3.8% (1.7) on seeds 86000+; five other weak cells
    there level.
  - The deviation is the members' disagreement, where the rows are thin. It is not how much a path varies.
- **g3 (g3s; `runs/gear/`, drivers `train1.sh`, `student3.sh`):** `sc5`'s noise reading put right
  (`singlecarrier.Rx.n0_read`), which k7s had learned to make up for: the reading alone lost up to 20% at 500 Hz (mpd +12).
  The `s5` to `s7` sets less every row read, or with the burst before it read, on `sc5`, and the `g1` sets in their place;
  the rest of k7's mix. k7's twelve members continued on it (g2le12). The student is k7s with g2le12's answers (LCB 0.5) only
  on the rows `sc5` read, or read the burst before (3.4%), its own on the rest (`cnp_outcome --only-band s5`).
  - g2s, the same with g2le12's answers on every row: 500 Hz +1.3% (26 cells, 24 seeds), but at 2400 Hz -0.4%, mpd 0
    -6.7% (1.8) and awgn +20 -2.5% (1.0). g3s: +0.8% and 0.0%.
  - g1s, with the `g1_intf` sets too: mpg and mpp +10 with interference at the band's edge +31% and +37%, and awgn +10 with
    steady carriers -26%, with a wandering SNR -8%, mpp +10 -5% (12 seeds). The model has no input that tells interference from
    fading. The receiver's noise profile does: p90 over its bands 12 dB or more apart in those sessions, under 1 dB without.
- **k7 (`runs/sc256/train.sh k7`):** k6's twelve members and student continued the same way on k6's mix and the `s7` sets.
  - Against k6s: mpg +25 at 2400 Hz +1.6% (SE 0.4, 36 seeds). The 500 Hz floor (mpg -10 to -8), which it was also meant for: no change (+0.6%, SE 5,
    on 24 fresh seeds after +13.6% on the first 12). lowlat-d +10 without single carrier: +1.7% (SE 4.4).
- **k6 (CNP, knows the 256-point modes; `runs/sc256/train.sh`, models in `runs/sc256/`):** k3's twelve members and student given
  the four modes (`cnp_outcome --extend --add single`), continued (`--labels --init --gap-weight 5`, lr 2e-4, 15 epochs; student at LCB
  0.5, 20 epochs, mean |dP| 0.0038) on k3's mix and the `s6` sets. `session_data_pilot`, `_ctl` and `_r2` (`runs/pilot487`) were part of that mix
  and are no longer on disk: trained without.
  - Untrained (`zero.npz`) the modes already gave +17% on strong 500 Hz cells, but -5% and -8% on mpp and mpg +25 at 2400 Hz.
  - Judged on seeds 51000+ to 55000+: docs/arq.md §8.
  - The FM profile's predictor holds the same weights and was not judged.
- **k1, k2, k3 (CNP, knows the `sc5` modes; `runs/sc500r/train.sh`, models archived in `runs/sc500r/`):** j2's
  twelve members and student given the band `s5`, its weights `s24`'s, and the ten modes (`cnp_outcome --extend --add single`), then
  continued three times (`--labels --init --gap-weight 5`, lr 2e-4, 15 epochs; student at LCB 0.5, 20 epochs) on j2's mix and the
  `s5a` sets (k1), and `s5b` (k2), and `s5c` (k3). Students' mean |dP| 0.0036 to 0.0037.
  - Judged on seeds 37000+ after each round, 500 Hz, mean of 39 cells: k1s +21%, k2s +25%, k3s +24%. k1s lost hilat-m, mpp -14 and
    awgn 20 (-14%). k2s kept only the last (-13%). k3s -4%.
  - Untouched seeds 38000+: the table in docs/arq.md §8.
  - The FM profile's predictor holds the same weights and was not judged.
- **j1le12 / j1s, j2le12 / j2s (CNP, knows the `sc24` modes; `runs/joint110/train.sh`, models archived in
  `runs/joint110/`):** one model for ACE, the nets and single carrier. j1: #609's r4l1..12 continued (`--labels --init
  --gap-weight 5`, lr 2e-4, 15 epochs) on the r4 mix, the sc1-sc4 sets, `session_data_ace565` (1000 sessions), and nn2's mix of
  the `session_data_nn1` and `nn2` sets; student from r4s at LCB 0.5 (20 epochs). j2: the same from j1, with the two j2 sets
  (students' mean |dP| 0.0032 and 0.0035).
  - Judged on the merged code against each stack's own model (r4s with single carrier on, ace565s_lcb05 without), 39 cells, 12 x
    600 s, PEP 5, seeds 34000+. j2s: single carrier with lite +1.0% (the defaults), with the estimator off +1.3%, neither
    +0.7%. awgn 10 with carriers +7 to +9% in all three.
  - 24 fresh seeds (36000+, 36100+) at the doubtful cells: with lite, hilat-m 20 +2.4 +- 1.1%, mpp -7 -8.4 +- 3.9%, mpp -8 -6.9
    +- 2.9% (8 bps), mpp -6 +2.8 +- 3.4%. Estimator off: hilat-m 20 -8.5 +- 2.9%, mpp -8 -7.8 +- 3.2%. Neither: awgn 10 +0.8
    +- 0.3% (j1s: -5.9%). On 34000+ awgn -18 is -5.9 +- 2.6% (2 bps) with single carrier on, mpd 20 -3.5 +- 1.2% with neither.
  - `full` was judged with j1s only: +0.6%. The FM profile's predictor holds the same weights and was not judged.
