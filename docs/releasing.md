# Releasing

TLDR: before running the Release workflow, do the chores below and merge
them into the branch being released. The workflow builds from that branch,
including the user's guide PDF, so anything merged afterwards misses the
release.

## Chores, in order

1. Speed sweep, if the release has significant modem or ARQ changes:
   [speedtests/README.md](speedtests/README.md#re-running-the-sweep).
2. User's guide: every release. Recipe below.
3. Metainfo `<releases>` entry, if the release deserves one
   (`tools/bump_version.sh` leaves it alone; it needs a hand-written
   description).
4. Draft the GitHub release with its notes and run the Release workflow
   (steps in the header of `.github/workflows/release.yml`). The workflow
   bumps the four version files, not the guide. To check the result before
   it goes public, tick `draft` (`-f draft=true`): everything runs, the
   Google Play upload included, but the GitHub release stays a draft. Publish
   it from its page, not by running the workflow again.

A pre-release is tagged `vX.Y.Z-alphaN`, `-betaN` or `-rcN` (N 1..29;
`tools/version_code.sh`). `pyproject.toml` and `uv.lock` hold its PEP 440
spelling (`X.Y.ZbN`); everything else holds it as tagged. The draft's
"Set as a pre-release" box is kept on publish. A release marked that way
is skipped by `releases/latest`, so README's download links keep pointing
at the last full release.

## Updating the user's guide

The guide is `docs/user-guide.md`, its screenshots are
`docs/user-guide-img/`. Text changes go up as a PR for the maintainer's
review, apart from code changes.

### 1. Survey what changed

`PREV` is the last release tag, `NEW` the version being released:

    git fetch origin --tags
    PREV=$(git describe --tags --abbrev=0 origin/master)
    git log --first-parent --format='%h %s' $PREV..origin/master

The merged PR titles are the list to work from. Then the paths the guide describes:

    git diff --stat $PREV..origin/master -- native/gui native/web     # screenshots, sections 3, 7, 8
    git diff $PREV..origin/master -- native/app/options.cpp           # flags: sections 3, 8 "Command line only"
    git diff --stat $PREV..origin/master -- native/apps tools/package_app.sh tools/make_installer.sh
                                                                      # monitor, audio check, downloads: sections 2, 9

For each user-visible change, decide: new text, changed text, or nothing
(internal changes and receiver tuning usually need nothing, though a
change to what the user sees on screen does).

### 2. Version number

The version appears in the header line and in the download filenames.
Check every hit is the version, then replace:

    grep -n "${PREV#v}" docs/user-guide.md
    sed -i "s/${PREV#v}/$NEW/g" docs/user-guide.md

Escape the dots if the grep shows a hit that isn't the version.

### 3. Screenshots

Retake a screenshot when the survey shows a change to what it shows:
a new or moved widget, a renamed setting, a new tab. Retake all of one
kind (GUI or web) together so they match. Keep the sizes so the PDF
layout holds:

| File | Size (px) |
|---|---|
| `gui-main.png` | 886 x 560 (the window's minimum width) |
| `gui-monitor.png` | 780 x 560 |
| `gui-settings-rig.png`, `gui-settings-station.png`, `gui-settings-modem.png` | 623 x 900 |
| `web-monitor.png`, `web-settings.png` | 1200 x 940 |

The pictures show two stations, W1AW and K2XYZ, joined by a simulated
channel with noise and fading, mid-file-transfer (section 7 says so; keep
it true). `scripts/guide_scene.py` sets it up: named pipes, the channel
(`scripts/channel_relay.py`), K2XYZ as a `data2g-host`, and W1AW as the
front end you name, with K2XYZ sending the guide itself over and over.
Its docstring has the command. Give W1AW a throwaway `--config`, never
your own settings file. For the GUI, run it on a spare X display
(`Xvfb :57`, `DISPLAY=:57 QT_QPA_PLATFORM=xcb`), size windows with
`xdotool windowsize` and grab them with `import -window`. For the web UI,
`native/web/tests`' Playwright (`npm ci`) with a 1200 x 940 viewport.

### 4. Text

- New features: add them where an operator would look (the tour of the
  screen, the settings reference, troubleshooting), not as a changelog.
- Changed behaviour: fix the existing text; don't append a note.
- New command-line flags: section 8, "Command line only".
- Removed features: delete their text.
- The contents list at the top is hand-maintained: update it with new
  sections.

### 5. Check the PDF

    docs/user-guide-pdf.sh /tmp/guide.pdf

Look at it: screenshots placed, no table overflowing the page. The script
header says how to run it without a local pandoc.

### 6. Merge

Open the PR, get it reviewed, merge, then run the Release workflow.
