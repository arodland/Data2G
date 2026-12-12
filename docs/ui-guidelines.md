# Data2G UI guidelines

Status: **draft**. These are rules for the operator-facing text and screens of
data2g-gui (Qt Widgets, `native/gui/`), data2g-web (`native/web/`) and the
Android app (Qt Quick, `native/android-app/`). They describe how the front ends
*should* look and read. The last section lists where today's code doesn't match
yet. Those are follow-up changes, not part of adopting this document.

The user's guide (`docs/user-guide.md`) is the operator's reference, and its
glossary (section 13) is where terms are defined. This document sets
which word the screens use for each term, and how they say things.

## 1. Spirit

Data2G looks like a radio program, not like a web service. Keep it that way.

- **Plain and traditional.** Use the platform's own widgets, fonts and colours.
  Don't add custom styling, branding, gradients, cards, icons-instead-of-words
  or animation. The waterfall and the constellation are the only pictures.
- **One screen to operate.** The main screen shows what the modem is doing.
  Settings sit behind one button or tab. An operator should never have to
  open a dialog during a contact.
- **Dense, but readable.** Hams expect numbers. Show them, in a fixed place,
  with units. Don't hide them behind clicks or replace them with gauges.
- **Defaults that work.** A setting that most stations should leave alone says
  "(default)" next to its default value. Don't add settings to avoid a decision.
  Each setting is a question the operator has to understand.
- **Same modem, same screen.** All three front ends show the same information
  in the same order, with the same names. A front end may leave something out
  (the Android app has no packet monitor). It may not rename it or move it
  somewhere else. Layout differs where the platform requires it.

## 2. Platform conventions

Follow the host platform where it has a convention. Follow this document where
it doesn't, or where the platforms disagree and one answer serves all three.

### Everywhere

- **Sentence case** for every label, button, menu item, tab, heading and
  window title: "Test PTT", "Refresh devices", "Decode on a worker thread".
  Proper nouns, acronyms and callsigns keep their own case. macOS asks for title
  case on menus and buttons. We accept that deviation in exchange for one set of
  strings.
- **Ellipsis** (`…`, U+2026, not three dots) on a command that opens a window
  or asks for more input before it acts: "Settings…", "Monitor…". Not on
  commands that act at once ("Clear", "Abort"), and not on toggles. Also used
  for an action in progress: "Starting…", "Saving…".
- **Settings**, not Preferences or Options. That is what Windows, current macOS,
  GNOME and Android call it.
- **Light and dark.** Follow the system's choice. Never hard-code a background
  colour on its own: a colour set for one mode needs its pair for the other,
  both meeting section 3's contrast rules. The waterfall and the constellation
  stay black in both, as test equipment does.

### Desktop (data2g-gui)

- A menu bar with **File** (Settings…, Exit or Quit) and **Help** (About
  Data2G). Keep the menus short. Commands in a menu also have a button only if
  they are used during operation.
- Standard shortcuts from `QKeySequence` (Preferences, Quit), never literal key
  combinations. Every menu item and button label has a mnemonic (`&`) that is
  unique in its window.
- The exit command is **Exit** on Windows and **Quit** on macOS and Linux, as
  each platform names it.
- Dialogs use `QDialogButtonBox` so the platform orders OK and Cancel. A dialog
  that applies settings has OK and Cancel. It doesn't add Apply.
- Forms use `QFormLayout`. It aligns labels the platform's way and sets each
  label's buddy, which screen readers and mnemonics need.
- Use the system palette (`palette()`), not style sheets, except for the
  semantic colours in section 5.
- Restore window size and position where the user left them.

### Web (data2g-web)

- Self-contained: no CDN, no web fonts, no external requests. The shack network
  may have no internet.
- Native HTML controls (`<button>`, `<select>`, `<input>`, `<fieldset>`,
  `<label for>`), not `<div>`s with click handlers. Use ARIA only where HTML has
  no element for the job (tabs, the waterfall speed menu). When you use it, use
  the whole pattern, including the keyboard behaviour (WAI-ARIA Authoring
  Practices).
- Works from 320 px wide (a phone held upright) to a desktop monitor without
  horizontal scrolling of the page. Tables and logs may scroll inside their own
  box.
- `prefers-color-scheme` for light and dark, and `prefers-reduced-motion` for
  anything that moves apart from the waterfall.
- System font stack. Size text in `rem` so the browser's text size setting
  applies.
- Ask before discarding unsaved settings (a tab change, a reload, Log out).

### Android

- Material conventions as Qt Quick Controls' Material style provides them. Use
  Controls types, not hand-drawn `Rectangle` buttons.
- Back behaves as Android users expect: closes a dialog, then leaves the app.
  While the modem runs, Back sends the app to the background, because the
  foreground service keeps the modem on the air.
- While the modem runs, the foreground-service notification is always shown.
  It says what the modem is doing in the same words as the main screen, and
  has a **Stop** action.
- Ask for a permission (microphone, USB, Bluetooth) at the moment it is needed,
  with a line saying why. If it is refused, say what no longer works and where
  to allow it.
- Draw edge to edge and inset from the system bars (`SafeArea`).
- Touch targets at least 48 dp square.
- Text sizes in points that follow the system font scale. Don't use
  `font.pixelSize`, which ignores it.
- No tooltips. Anything a desktop tooltip says that the operator needs goes in
  a visible hint below the control.

## 3. Accessibility

The target is WCAG 2.2 level AA for the web UI, and its equivalent on desktop
and Android. Operators include people who are blind and operate by screen
reader, people with low vision or colour blindness, and people who can't use a
mouse. A modem that only sighted mouse users can run keeps them off the air.

### Colour

- **Never colour alone.** Every coloured state also has text or a shape:
  the BUSY and TX lamps carry their words, CLIP is a word, burst results are
  words, our own transmissions in the monitor are orange *and* marked `TX`, and
  the red Audio counters also have numbers. A new indicator follows the same
  pattern.
- **Contrast**: 4.5:1 for text (3:1 for text 18 pt or 14 pt bold and larger),
  3:1 for the edges of controls, focus rings, lamps that are off, and the parts
  of a graphic that carry meaning. Check both light and dark. Dimming with
  `opacity` usually fails: use the platform's secondary text colour instead.
- The semantic colours in section 5 were chosen to be told apart with the common
  forms of colour blindness. A new one needs the same check.

### Keyboard

- Everything that can be done with a pointer can be done from the keyboard:
  the waterfall speed menu (context-menu key, Shift+F10), clearing CLIP, every
  button and setting.
- Tab order follows reading order: left to right, top to bottom.
- Focus is always visible. Don't remove the platform's focus ring. Restyle it
  only if the result still meets the 3:1 contrast rule.
- Escape closes menus and dialogs (Cancel). Enter activates the default button.

### Screen readers

- Every control has an accessible name, normally from its visible label:
  `QFormLayout` buddies on desktop, `<label for>` on the web, `Accessible.name`
  on any QML control whose label is a separate `Label`. A control without a
  visible label (an icon, the waterfall) gets one with `setAccessibleName`,
  `aria-label` or `Accessible.name`.
- The waterfall and the constellation are pictures. Give each an accessible
  name and description that say what they show. Everything an operator acts on
  from them (receive level, CLIP, mode) is also available as text.
- Announce changes that matter, politely and rarely: link state, BUSY on and
  off, TX on and off, the modem stopping, errors. Use `aria-live="polite"` on
  the web, `QAccessibleEvent` on desktop and `Accessible.announce()` on
  Android. Don't announce every burst or every counter tick. A screen-reader
  user should be able to follow a contact without being interrupted every
  second.
- Tables have header cells (`<th>`, `QTableWidget` headers) so each cell is read
  with its column name.

### Size and layout

- Respect the system text size. Layouts reflow at 200% text size (web: 400%
  zoom at 1280 px wide) without clipping or overlapping text.
- Don't make anything blink or flash. The waterfall moves because it is a
  waterfall. It runs at the speed the operator chose, and 1 fps is offered.
- No time limits. A dialog or message stays until the operator dismisses it.

### Help text

- Tooltips (and the web's `title`) explain. They never carry anything the
  operator needs to operate: touch screens can't hover, keyboards often can't
  reach them, and screen readers announce them inconsistently. If a setting
  can't be understood from its label, its value and a visible hint, put the
  explanation in a visible hint and in the user's guide.
- The same setting's help says the same thing in every front end.

## 4. Vocabulary

Use one word for each thing, the same in every front end, window, log line and
release, and the same as the user's guide. Before adding a term, look here and
in the guide's glossary. A term that isn't in either needs an entry in the
glossary in the same change.

Renaming a term costs operators who learned the old one and makes old
screenshots, forum posts and videos wrong. Rename only to fix a real
conflict, change every front end and the guide together, and mention it in the
release notes.

### Things on the air

| Use | Meaning | Not |
|---|---|---|
| **burst** | One transmission by one station, key-down to key-up. | frame, packet, transmission (as a count) |
| **turn** | One station's burst in a session. | over |
| **codeword** | A block of data with its own error correction and checksum, the unit acknowledged and resent. | block, frame, FEC block |
| **mode** | One of the submodes, named as `w48-16qam-r3/4`. "Submode" only where it must be told apart from connected or broadcast operation. | gear, speed level, profile |
| **mode name** | Written exactly as the code names it, lower case, in monospace where the platform allows. Never capitalised, even at the start of a sentence: rephrase. | `W48-16QAM`, "16-QAM wide" |
| **`x8`** after a mode | The burst's codeword count. | |
| **session** | A connected-mode contact, connect to disconnect. | connection (that is the TCP link to an application), link, QSO, call |
| **call**, **connect**, **disconnect** | Starting a session, it being made, ending it normally. | dial, link up, hang up |
| **abort** | Ending a session at once, with no disconnect handshake. | cancel, kill, drop |
| **broadcast** | A transmission to anyone listening, without acknowledgment. | UI, unproto, datagram |
| **broadcast group**, **broadcast mode** | As in `docs/broadcast.md`. | channel, topic |
| **nod** | The short tone reply on the slowest modes. | blip, short ACK |
| **acknowledgment** (ACK in tight space) | A receiver's report of which codewords arrived. | ack (lower case) in prose, receipt |
| **resend** | A codeword sent again. | retransmit, retry, repeat |
| **ID** | Automatic identification: an **ID frame** (Data2G) or a **CW ID** (Morse). | beacon, ident |
| **front** | The tone sequence ahead of a burst. Needs a glossary entry before more settings use it. | preamble (that's part of the front), sync |
| **gear shifter** | What chooses the mode for each burst. | rate adaptation, the model, the AI |

### The station and its parts

| Use | Meaning | Not |
|---|---|---|
| **Data2G** | The project and the program, in that spelling. | DATA2G, data2G, D2G |
| `data2g-gui`, `data2g-web`, `data2g-host` | The programs, only where the executable matters (in monospace). Otherwise **the GUI**, **the web UI**, **the Android app**. | |
| **modem** | The running Data2G engine: "Start the modem", "The modem stopped". | station (for the program), TNC (except in the Android app's name), engine, service |
| **station** | A radio station: "this station", "the other station". | node, peer (on screen) |
| **callsign** | One word. | call sign, call, MYCALL |
| **radio** | The transceiver. | rig (except in "rig control"), transceiver, TRX |
| **rig control** | Controlling the radio from the computer: CAT, or the Hamlib settings. | CAT control, radio control |
| **CAT**, **PTT**, **VOX**, **TCI**, **CM108** | As in the glossary. Spell out once in the guide, not on screen. | |
| **keying** | How the transmitter is switched on: the **PTT** settings group and its **Keyed by** setting. | |
| **None** (keying) | Data2G doesn't key the radio. Either the radio keys itself on the audio (VOX), or the application keys it from the PTT ON and PTT OFF it sees on the command port. Label it so that both readings fit: "None (VOX or the application)". Never "VOX" alone. | VOX (as the option), no PTT, off |
| **sound card** | The audio interface. Its **input** is from the radio and its **output** to the radio. Say so where it could be misread: "Input (from the radio)". | audio device, soundcard |
| **transmit level** | The level Data2G sends at, in dB below full scale. | output volume, TX gain, drive |
| **receive level** | The audio level Data2G hears, in dBFS. | input volume, RX gain |
| **application** | A program that uses Data2G over VARA or KISS (Winlink Express, Pat, Ragtime). | client, host, app (that is ours) |
| **connection** | An application's TCP connection to Data2G. | session, link |
| **command port**, **data port**, **KISS port**, **listen address** | As in the glossary. | |

### On the screen

| Use | Meaning | Not |
|---|---|---|
| **waterfall** | The spectrum display. | spectrum, spectrogram |
| **level meter** | The receive level bar. | VU meter, S-meter |
| **CLIP** | The receive audio reached full scale. Always this word, in capitals. | OVL, OVER, clipping (as the indicator) |
| **constellation** | The plot of received symbols. | scatter plot, IQ plot |
| **BUSY** | Data2G hears a signal on the frequency. Amber lamp. | DCD, CHANNEL BUSY, carrier |
| **TX** | Data2G is transmitting. Red lamp. It lights whenever Data2G sends audio, whoever keys the radio, so it is right with keying set to None too. | PTT (as the lamp), ON AIR, keyed |
| **burst log** | The table of bursts: Time, Mode, SNR (dB), Result. | activity, history, bursts |
| **log** | The program's own message log. | activity, console, debug output |
| **monitor** | The decoded dump of every burst heard and sent. Its on/off control is **Monitor packets**. | packets, packet log, sniffer |
| **Audio counters** | Overflows, dropped, backlog, late, underruns, decode dropped. | audio trouble, audio errors |
| **dial** | The radio's frequency, from rig control or TCI. | frequency, VFO, QRG |
| **status bar** | The line with the callsign, ports and audio devices. | |

### Values

- **Link states**: Listening, Connecting to W1AW, Connected to W1AW (BW2300),
  Disconnecting from W1AW, Stopped. Use the same words in the GUI, the web UI,
  the Android status line and its notification.
- **Burst results**: OK, Incomplete data (5/8), Undecoded, Lost. Same words,
  same order, everywhere.
- **SNR** is always the displayed (PEP) scale: peak signal power against the
  noise in 2500 Hz (see AGENTS.md section 11). A number on another scale must
  not appear next to it unlabelled.
- **Units**: SI, a space before the unit (500 Hz, 12 s, 2.4 kB, -18 dB). Bytes
  are B and kB (1000 bytes). Rates are bps. The dial is in MHz with four
  decimals (14.1030 MHz). Levels are dB, or dBFS where full scale is meant.
  Use a real minus sign (−) where the platform's font has one, and tabular figures
  in columns.
- **Times** in the burst log and monitor are local, 24-hour, `HH:MM:SS`.
- A missing value is shown as a dash (`-`), never as blank, `0`, `null` or
  `undefined`.

## 5. Look

### Semantic colours

These are the only colours the front ends choose themselves. Define them once
per front end (a constant in C++, a CSS custom property, a QML singleton) and
use the same values in all three.

| Name | Meaning | On dark | On light |
|---|---|---|---|
| busy | The BUSY lamp, levels near the top | `#e6a01e` | `#e6a01e` |
| tx | The TX lamp, CLIP | `#f03c3c` | `#f03c3c` |
| own | Our own transmissions in the monitor | `#f0a040` | `#b86400` |
| error | Errors, Audio counters above zero | `#e05050` | `#c03030` |
| good | Level in range | `#3cb44b` | `#2e7d32` |

A lit lamp has black text on its colour in both modes. A lamp that is off
uses the platform's secondary text colour for its text and border, and meets
3:1 contrast.

### Layout

The main screen is the same top to bottom in every front end. Leave out what a
platform doesn't have, but don't reorder:

1. Waterfall (with the level meter and CLIP), and the constellation beside it
   where there is room.
2. Status values: Link, Mode, Received, Sent, Audio, Dial.
3. Lamps and controls: BUSY, TX, Abort, Monitor packets, Monitor…,
   Settings….
4. Burst log, newest first.
5. Status bar (desktop: the window's status bar; web: the header; Android: the
   notification and the status line).

Settings are grouped and ordered the same way in every front end. Groups:
Station, Audio, Rig control, PTT, Transmit, Session, Ports, Recording, Web UI
password. A setting that applies only to one front end goes at the end of the
group it belongs to, never in a group of its own.

Within a group, put the common settings first, and settings that depend on
another setting right after it. Hide fields that don't apply to the current
choice (a PTT port with keying set to None). Don't just disable them.

### Text

- Monospace only for mode names, logs, the monitor, hex dumps, file paths and
  command-line flags. Everything else uses the system font.
- No bold for emphasis in running text. Bold is for group headings and lit lamps.
- Capitals only for lamp words and acronyms. Never for emphasis.

## 6. Language

Write for an operator at the radio, not for a developer. They know ham radio.
They don't know Data2G's internals.

### Labels and buttons

- A **button** says what it does, as a verb: "Test PTT", "Refresh devices",
  "Save", "Grant access". Not "OK" unless it closes a dialog, and never "Submit"
  or "Go".
- A **label** names what follows it, as a noun phrase, without a colon on Android
  and on the web. On desktop, `QFormLayout` adds the platform's colon. Labels
  of value pairs in a grid ("Link:", "Mode:") keep the colon on every platform.
- A **checkbox** or **switch** says what is true when it is on, positively:
  "Monitor packets", "Accept connections from the network". Not "Disable …",
  and never a double negative.
- An **option** in a list is short and parallel with its neighbours. A brief
  explanation goes in parentheses after it: "VOX (the radio keys on the audio)".
- Units go in the control's suffix (`setSuffix`, a `<span>` after the input) or
  the column header "SNR (dB)", not in every cell.

### Sentences

- Short, active, present tense. One idea per sentence.
- Say what happened, then what to do: "Microphone access was denied. Allow it
  in Android's settings for this app." "The two passwords don't match."
- Name the thing in the operator's terms, not the code's: "The radio didn't
  answer on COM5" rather than "rig_open: -5 (IO error)". Put the technical
  detail in the log, and point to it if it is needed: "(see the log)".
- Contractions are fine (don't, isn't). "Please", "sorry", "oops", exclamation
  marks and humour are not.
- Don't blame the operator, and don't overstate: "Nothing plugged in" rather than
  "You must connect a device!".
- A warning says what will happen and offers a way to avoid it: "These changes
  restart the modem: the session will end and applications will be
  disconnected."
- Write numbers as digits. Write out "per", not `/`, in prose.
- Don't use internal enum names, flag names or Python/C++ identifiers on screen.
  The exception is a command-line flag the operator typed: "Audio is
  `--audio-io jack` for this run."

### Translation readiness

Data2G ships in English only. Write so that translation stays possible:

- Every operator-visible string goes through `tr()` (C++) or `qsTr()` (QML).
  The web page keeps its strings in one place.
- Build sentences from whole templates with placeholders (`tr("Connected to
  %1")`), never by joining fragments with `+`. Use `%n` for plurals.
- Don't put text in images.

## 7. Making a change

For any change to operator-visible text or layout:

1. Look up each term in section 4 and the guide's glossary. Add what's missing.
2. Make the change in every front end that has the feature, in the same PR. If
   one can't have it, say why in the PR.
3. Update the user's guide (AGENTS.md section 14), and its screenshots if the
   change shows in one.
4. Check light and dark mode, keyboard-only operation, and a screen reader
   (Orca or NVDA on desktop, VoiceOver or NVDA with a browser, TalkBack on
   Android) for anything you added that a screen reader would reach.
5. Check 200% text size on the page or screen you touched.
6. In the PR, list any term you added or renamed.

`native/gui/test_gui.cpp` finds widgets by object name. Labels can change
without breaking it, but keep the object names.

## 8. Where the code differs today

Known differences from the rules above, as found when this draft was written.
Each is a candidate follow-up change. None is fixed by this document.

Vocabulary:

- The web UI's main tab is **Monitor**, which collides with the packet monitor.
  Android calls the same screen **Modem**. Proposal: **Modem** everywhere, and
  the web's **Packets** panel becomes **Monitor**.
- The monitor toggle is **Monitor** (GUI) and **Monitor packets** (web).
- The Android app's **Activity** list is the program log. Call it **Log**.
- The GUI and web UI label the transmit lamp **PTT**. Android's header already
  shows **TX**, but its status line says **Transmitting**.
- Radio vs rig: the GUI has a **Rig** tab and a **Rig** field. Android has
  **Radio** and **Rig control**.
- Keying: **Keyed by** (GUI, web) and **Transmit keying** (Android).
- The no-keying option reads as VOX only: "None (VOX)" (GUI, web, the user's
  guide's table in section 4), "VOX (the radio keys on the audio)" and "No rig
  control: the radio's VOX keys it" (Android), and the GUI and web tooltip
  "None: never key (the rig keys on the audio)". None of them mention an
  application keying the radio on PTT ON and PTT OFF. The guide's own text for
  the option mentions it only in passing.
- Transmit level: **Output volume** (GUI, web) and **Transmit level** (Android).
- Link states are lower case in the GUI ("listening"), capitalised on Android
  ("Listening"). The GUI shows the raw enum names "idle" and "closed".
- Burst results are lower case ("ok", "undecoded").
- Session vs link: the status value and a settings group are both called
  **Link**. Proposal: **Session** for the settings group, and keep **Link:** as
  the status value's label.
- "Client" appears on screen (Abort's tooltip, the restart warning,
  Android's "Connecting a client"). The guide says "application".
- The web's save message says "station running" and "the station is stopped",
  meaning the modem.
- Audio counters are "Audio:" (GUI, web) and "Audio trouble:" (Android), with
  different fields.
- "front" is used in a setting ("Drop fronts in sessions") but is missing from
  the glossary.

Platform conventions:

- The GUI uses three dots ("Settings...", "Browse...") rather than `…`.
- The exit command is **Exit** on every platform.
- The GUI's monitor window hard-codes a black background and grey text. It
  doesn't follow the system palette, so it needs a light-mode pair or an
  explicit decision that it stays dark.
- Android text uses `font.pixelSize`, which ignores the system font scale.
  Hints are dimmed with `opacity: 0.7`, which may fail contrast.
- The Android app sets no style or theme, so it likely runs in a light theme
  whatever the system's dark-mode setting. Not checked on a device.
- Semantic colours differ: Android's TX/error red is `#c62828` and its "good"
  green `#2e7d32` on both themes, against `#f03c3c`/`#3cb44b` elsewhere.

Accessibility:

- The waterfall speed menu (GUI and web) and clearing CLIP are reachable only
  with a mouse.
- The waterfall and constellation have no accessible names. The web's are
  bare `<canvas>` elements.
- No front end announces link state, BUSY or TX changes to screen readers.
- Several settings are explained only in tooltips or `title` attributes (Nods,
  Drop fronts, Noise rule, Decoder effort, Build ahead, TX audio path). Android
  shows hints, desktop and web don't.
- QML labels sit beside their controls without `Accessible.name` on the
  control.

Language and translation:

- Android's QML strings aren't wrapped in `qsTr()`, and some are built by
  joining fragments ("KISS on port " + …).
- Mixed casing in a few labels and options. Check each one against section 6
  as you touch it.
