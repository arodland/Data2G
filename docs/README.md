# docs/

Start with [ARCHITECTURE.md](ARCHITECTURE.md). Specs describe the code as it
is and are kept current; plans are history: what was decided and measured
at the time, with names that may since have moved.

| Doc | Kind | What |
|---|---|---|
| [user-guide.md](user-guide.md) | Guide | For operators: installing, radio setup, connecting apps, the modem in plain terms, the screen, troubleshooting. `user-guide-pdf.sh` makes the PDF; the release workflow attaches it to each release. |
| [ui-guidelines.md](ui-guidelines.md) | Guidelines (draft) | For the GUI, web UI and Android app: platform conventions, accessibility, one vocabulary for Data2G's terms, plain language, and where the code differs today. |
| [releasing.md](releasing.md) | Recipe | Release chores: speed sweep, the user's guide (survey, version, screenshots, text), then the Release workflow. |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Map | Pipelines, layers, Python and native, the parity contract, where to start. |
| [protocol-spec/](protocol-spec/README.md) | Spec | Standalone Data2G 1.1 HF wire protocol specification: per-chapter LaTeX sources (`build.sh` compiles the PDF), vector illustrations, and machine-readable JSON/binary reference tables (`data/`). |
| [arq.md](arq.md) | Spec | The connected ARQ protocol: burst layout, control word, sessions, the gear shifter, state agreement. |
| [bulk.md](bulk.md) | Experiment | data2g-bulk: one-way text transfer with RV 1 copies and timed bursts, and its studies. Not finished, no native port; may be reworked or dropped. |
| [broadcast.md](broadcast.md) | Spec | Broadcast over KISS: named groups, group keys, rate-shifting reports. |
| [analog-slots.md](analog-slots.md) | Draft (shelved) | Client-defined analog latents (SSTVAE pictures, RADE voice) over Data2G: the API, the burst, hybrid ARQ, open questions. Shelved: Part 97 rules out mixing data and image/phone in one session. |
| [sounding.md](sounding.md) | Tool | Over-the-air sounding: every mode in one WAV, and an offline report on a recording of it (decodes, genie channel, waveform integrity, the thresholds' predictions). |
| [outcome-training-data.md](outcome-training-data.md) | Provenance | Every dataset in the outcome model's training mix and how to rebuild it. |
| [native-port-plan.md](native-port-plan.md) | Plan (history) | The C++ / Qt port, phase by phase. Its threads, frozen-data and conventions sections still hold. |
| [modem73-ideas-plan.md](modem73-ideas-plan.md) | Plan (history) | Ideas taken from modem73 and aicodix/modem: the blanker, KISS channel access, studies. |
| [interference-plan.md](interference-plan.md) | Plan (history) | Interference in the session simulator, and how the outcome model should account for it, with results. |
| [universal-front.md](universal-front.md) | Proposal | #375 for 1.0: one FSK front family that names the burst's band, a 12-bit floor header, idle listening on those templates alone. Measurements and open items. |
| [neural-estimator-plan.md](neural-estimator-plan.md) | Proposal | A small neural channel estimator in the receiver: what the study found, distillation, and the gates to a release. |
| [bicm-id-study.md](bicm-id-study.md) | Study (shelved) | Iterative demapping: up to 0.6 dB on the learned 64/256-point modes, not worth its CPU for now. |
| [single-carrier-study.md](single-carrier-study.md) | Study (prototype) | #555: single-carrier modes in 2400 and 2800 Hz with a turbo receiver, against the OFDM and FSK modes at equal PEP. The 2400 Hz ones are on by default. |
| [single-carrier-500hz-proposal.md](single-carrier-500hz-proposal.md) | Plan (proposal) | Single-carrier modes for the 500 Hz cap: a rough screen against `n10`, the waveform, compatibility, and a staged plan with a go/no-go first. |
| [single-carrier-500hz-study.md](single-carrier-500hz-study.md) | Study | The 500 Hz single-carrier modes' go/no-go against `n10`: passed. The frozen design, the final measurement, dropped fronts, false locks. Python behind `DATA2G_SC500`. |
| [fm-single-carrier-study.md](fm-single-carrier-study.md) | Study (screen) | Single carrier on FM against `f55` and `f108` (FM's bands until protocol 7) at the same rate and width: 0.8 to 3.7 dB better from 64 points up on static paths, no use below. Also better mic settings for OFDM. |
| [fm-movable-sc-study.md](fm-movable-sc-study.md) | Study (screen) | Single carrier on FM's movable bands, HF's waveform or cyclic blocks, against movable OFDM: 1.5 to 2.5 dB better on mobile, 0.1 to 1.5 on static paths. What roll-off, blocks, ladder and receiver it wants. |
| [fm-adaptive.md](fm-adaptive.md) | Plan (built) | FM bursts whose band, tilt, level and symbol length the receiver chooses behind a narrow opening that every radio passes: measurements and the format (FM protocol 7). Also a deviation reading from hiss, and what a wider band would add. |
| [long-ofdm-study.md](long-ofdm-study.md) | Study (not adopted) | OFDM with twice the carriers and half the symbol rate and pilots, against single carrier: better than today's grid, level with single carrier only at the top. |

Elsewhere: [native/README.md](../native/README.md) (the port's layout),
[data2g/codes_data/README.md](../data2g/codes_data/README.md) (committed
model and code data), [scripts/README.md](../scripts/README.md),
[tools/README.md](../tools/README.md).
