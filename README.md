# Data2G

Data2G is an HF data modem designed to foster fun and experimentation in amateur radio. You get state-of-the-art speeds and error correction (up to 6400 bits per second net throughput on a good channel), a flexible programming interface (compatible with apps that expect the VARA HF TNC, but extended), and most importantly it's open-source and free to use without speed restrictions.

And did I mention [it's fast](docs/speedtests/README.md)?

Both connected (hybrid ARQ) and broadcast (FEC) modes are available.

A 2400Hz channel is required for full speed but Data2G can be configured for a maximum bandwidth of 500Hz to fit within narrowband segments of the bandplan.

## Status

Data2G is beta-quality software, but it has proved fairly reliable. As of the 1.0 release (December 27th, 2026) the on-air protocol is stabilized and is not expected to change for some time. Any fully backward-incompatible change will be the occasion for a 2.0 release.

The Data2G 1.0 protocol has an extensibility mechanism: in connected (ARQ) sessions, the peers agree on a set of features they both support, so that if new features (such as a 2700 Hz mode) are introduced in the future, they will be usable by users who upgrade, while older nodes will remain working, just without access to the new features. For broadcast traffic, provision is made for new frame types so that a node receiving them is aware that it's receiving something that it doesn't know how to decode, and how long it will be on-air, even though it can't do anything with the content.

Although we're proud of our work, this is free software provided without warranty. Use your judgment before making it a part of any critical or life-safety application.

## Versatile

Data2G has a VARA-compatible TNC for connected mode (Winlink, BBS), and a KISS TNC for applications like HF APRS. But there is also an extended non-connected mode where apps can send frames to designated "broadcast groups", with full control over the mode they're using, and subscribe to those groups on KISS ports. This lets you build chat or other sorts of interesting apps on top of Data2G without having to stick to the in-order guaranteed-delivery ARQ model.

There is also an experimental option to detect connected-mode AX.25 over KISS and enable automatic rate shifting using metadata injected into the burst headers, so that you can go much faster than the default robust KISS mode, under good conditions.

## Monitorable

The spec is open, and Data2G comes with a built-in monitor mode that shows all decoded packets, with session reconstruction, and sender and receiver callsigns if you've heard the CONNECT or ID bursts. In the GUI, monitoring is a switch that runs whether or not the monitor window is open, and it includes your own transmissions (in their own color), so both sides of your sessions are followed.

## Modern Techniques

Data2G uses a number of advanced techniques, and all of them have been extensively tested and optimized through
simulated end-to-end QSOs to prove their value.

* **Orthogonal Frequency-Division Multiplexing**: OFDM with pilots for equalization and cyclic prefix for multipath resistance is hardly a new idea anymore, but it's incredibly reliable and widely used.
* **Crest-Factor Control**: The biggest problem with OFDM, especially for hams, is that combining multiple carriers increases "crest factor", or peak-to-average power ratio. Our equipment and our regulatory limits cap our peak envelope power (PEP), and a high PAPR means a low average power, which means less energy received, which means less bitrate (or less reliability). Data2G uses an advanced iterative clipper tuned to every single submode to give the best "PEP-fair" sensitivity. All of VARA HF's data modes have 9 dB PAPR, while Data2G's range from 0.14 dB to 8.38 dB, with 30% being above 4 dB. This translates directly into reliability.
* **Optimized Constellations**: Instead of square constellations, the 64-QAM and 256-QAM modes use constellations that are optimized for SNR through the clipper, giving them lower PAPR at their optimal decode points.
* **Active Constellation Extension**: 16-QAM doesn't benefit from the above tuning. Instead, 16-QAM modes work with the clipper to push distortion onto the 12 "outer" constellation points (which are free move away from the center without harming decode accuracy) and keep it off of the 4 "inner" points (which have neighbors on all sides and can't afford to move at all). This allows tighter clipping, and lower PAPR.
* **Long-block QC-LDPC codes**: Similar to the ones used in WiFi and 5G, these provide incredibly strong error recovery on the data frames with an affordable soft-decoding algorithm.
* **Polar codes**: Also found in 5G, these protect acknowledgments (and a few data submodes) with even higher redundancy.
* **Hybrid ARQ**: When noise and fading prevent a codeword from being decoded, the re-sent codeword carries different parity bits from what was sent the first time. The receiver can soft-combine the two copies of the data bits with the two different sets of parity bits, giving an even higher chance of recovery than with a simple resend.
* **Decision-Directed Channel Re-Estimation**: With enough CPU, every symbol can be an equalization pilot. Pulls a few dB out of thin air under fast QSB, improving usable transfer rates by 5 to 20 percent in some cases.
* **Transparent Compression**: Text takes up less airtime, automatically, with no cost to binary data.
* **Intelligent Rate Shifting**: The receiver feeds the current band conditions to a very small neural net model which was trained on thousands of simulated sessions spanning over a quarter million transmissions in varying conditions. The model is used to predict which mode has the best balance of speed and probability of being decoded.
* **Submode Zoo**: Many modems have a carefully crafted set of modulations, arranged in a "ladder" from slowest and most robust to fastest and most fragile, so that their rate-shifters can "climb the ladder" when conditions are good and go back down it when conditions are poor. Data2G has 50 submodes spanning four bandwidths, seven modulations, and a gamut of parity levels. They don't fall into a "ladder", but each one is the best possible mode under _some_ set of conditions, whether that's high SNR, low SNR, fast fading, slow fading, or acknowledging packets as fast as possible. If it isn't somewhere on the Pareto frontier, it gets dropped.

## Applications Tested with Data2G

* [Ragtime](https://github.com/baitisj/ragtime) by AG7EW: a very nice chat client for Data2G, with broadcast and connected messaging, direct file-transfer, broadcast file-transfer with fill-ins (a la FLAMP), and experimental chat fill-ins.
* [PixelQSO](https://github.com/tcarwash/pixelqso) by AG7SU: Some people say FT8 is like stamp collecting. What if it was card collecting instead, and you got to make the art for your own cards?
* [Pat](https://github.com/la5nta/pat) by LA5NTA: The Pat Winlink client can send and receive email using Data2G if you configure it as VARA HF. There are (as of this writing) no RMS servers running Data2G, but P2P works fine.
* [VarAC](https://www.varac-hamradio.com/) by 4Z1AC: Has a few glitches, and is full of VARA-specific opinions about operating procedures and frequencies. Consider using Glissando instead. But if you configure it to avoid stepping on actual VARA users, it's possible to use all of VarAC's features with Data2G.

Honorable mention:

* [Glissando](https://github.com/baitisj/glissando) by AG7EW: a nifty (and cool-sounding) chat mode of its own, that works down to lower SNR than Data2G. The Glissando client was the original testing ground for what ended up becoming Ragtime.

## Installing and Running

The User's Guide covers installing, radio setup, connecting applications, and what everything on the screen means. Read it [online](docs/user-guide.md) or as a [PDF](https://github.com/arodland/Data2G/releases/latest/download/data2g-user-guide.pdf).

Go to the [Releases page](https://github.com/arodland/Data2G/releases/latest) and find the download for your platform. Windows, macOS, and Linux are supported. Data2G-GUI is the GUI app with a live waterfall and settings dialog, while Data2G-Host provides all of the same features headless, with command-line flags.

Most 64-bit Intel and all Apple Silicon machines should have plenty of horsepower to run Data2G.

A Raspberry Pi 4 can handle it if it isn't doing very much else, but it might be slightly slow in replying to long packets at the highest speeds, and it might lose a dB or two of sensitivity due to not having enough CPU for decision-directed decoding. A Raspberry Pi 5 or similar can run Data2G with room to spare. You must be running a 64-bit OS version.

## Developing

`data2g/` is the Python reference implementation, which defines the on-air format; `native/` is the C++/Qt port that ships as `data2g-host` and `data2g-gui`, tested against the Python. Start with [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): the TX and RX pipelines, the module map on both sides, how the parity tests work, and where to start for each kind of change. [docs/README.md](docs/README.md) indexes the protocol specs.

```
uv sync --extra dev
uv run pytest tests -q                # the Python reference
tools/build_native.sh --test          # build native/, then ctest and pytest --native
```

## Registration

Print out one of [these](docs/id-card/data2g-id-card.png), fill in your name, and keep it in your wallet. Or not — you'll still have access to all features and Data2G will report `REGISTERED` to clients even if you don't.

## Discuss

Join the [Digital Oddballs Radio Club Discord](https://discord.gg/JJgNszRMce).

## LLM Use

Oh yes, lots. I'm a professional programmer with decades of experience, and an experienced amateur radio operator. I've been mixing the two for quite some time. I like to think that I know what I'm doing when it comes to developing multiplatform ham apps. When it comes to DSP and error-correcting codes, I know the principles, but I'm not an expert on the details, especially the details of doing them _efficiently_. I set the goals and the direction, Claude turned the spec into tests and the tests into code, and created something that would have taken me years otherwise. It's occasionally a bit spaghetti, but it's actually reasonably understandable.

## License

[Artistic License 2.0](LICENSE), with an [additional permission](LICENSE_exception): an application that embeds Data2G may expose its control and data ports to other programs, provided the application is a significant work of its own and not a thin shell over Data2G.

Data2G incorporates features from [Ion](https://github.com/jesseforkum/ion-hf) by N0JLF. Ion is distributed under the terms of the [Apache License, v2.0](LICENSE_ion).
