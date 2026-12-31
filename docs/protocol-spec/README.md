# Data2G 1.1 Wire Protocol Specification

Standalone, multi-chapter wire protocol specification for Data2G 1.1 (HF profile, release 1.1.0; compatible with 1.0, see Appendix C), renderable offline to a publication-quality PDF alongside machine-readable reference tables and golden test vectors.

## Layout

- `main.tex`: Master LaTeX document, typography, macros, and front matter.
- `chapters/01-introduction.tex` .. `12-extensibility.tex`: One source file per normative chapter.
- `chapters/A-reference-tables.tex`, `B-external-data-manifest.tex`: Printable quick-reference tables and the SHA-256 manifest/schemas for `data/`.
- `chapters/C-revision-history.tex`: What each version of the protocol changed.
- `export_spec_data.py`: Deterministically exports `data/*` and vector illustrations `figures/*.pdf` directly from the normative Python package (`data2g/`).
- `data/`: Standalone JSON reference tables (header generator matrices, constellations, Bussgang/regrowth/front levels, single-carrier bands and header code, QC-LDPC shifts, non-binary GF($M$) LDPC matrices, frozen BICM interleavers & Polar info sets, Hand formats, golden test vectors) plus `zdict.bin`.
- `figures/`: Vector PDF figures incorporated into the compiled specification.
- `build.sh`: Reproducible offline PDF build script (`pdflatex`).

## Building the PDF

```sh
docs/protocol-spec/build.sh                                   # writes docs/protocol-spec/data2g-1.1-protocol-spec.pdf
docs/protocol-spec/build.sh --regenerate /tmp/protocol.pdf    # re-exports data/ & figures/ from data2g/, then builds PDF
```
