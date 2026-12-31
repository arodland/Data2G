# data2g-web browser tests

`web.test.js` drives data2g-web's page (`native/web/index.html`) in Chromium
through [Playwright](https://playwright.dev). It holds the page to
`docs/ui-guidelines.md`:
- the settings in four parts, with visible help
- the tabs and the waterfall menu from the keyboard
- names and announcements for screen readers
- reflow at 320 px and at 200% text
- no unsaved settings lost without a question
- the login page's wrong-password handling
- the monitor's label and colour for data sent again, and its choice to follow other stations' sessions
- the constellation plot's dimmed and amber dots

Each run starts its own data2g-web, with a temporary config, free ports and
audio from a named pipe. The tests write the audio at real time: silence, or
full-scale noise when one needs CLIP. They need a POSIX system for `mkfifo`.
They are not run in CI yet.

## Running

Build data2g-web first (`tools/build_native.sh`, or any build with
`DATA2G_BUILD_HOST=ON`). Then, from this folder:

    npm ci                        # Playwright, as package-lock.json pins it
    npx playwright install chromium
    npm test

`DATA2G_WEB=/path/to/data2g-web` tests another build than
`native/build/data2g-web`. Where Playwright and its Chromium are already
installed globally, as in Claude Code's cloud sessions, skip the first two
steps and run `node --test web.test.js` directly.

A failure prints the step and what the page showed instead. A test that
times out waiting for `nav` couldn't log in: data2g-web refuses logins for a
second after a wrong password, which the first test checks and then waits out.

## Why Playwright, and why plain Node

Playwright is Microsoft's browser-automation library (Apache 2.0, actively
maintained). It is used only here, for development; nothing ships with it.
The tests use Node's own runner (`node:test`), so Playwright is the only
dependency.
