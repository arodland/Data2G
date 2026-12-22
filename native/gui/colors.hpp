// The semantic colours of docs/ui-guidelines.md section 5: the only colours
// the GUI picks itself (everything else is the system palette). The web UI
// and the Android app use the same values. `dark` is the background's side:
// dark_background() for a widget on the palette's window colour, true on the
// black waterfall, constellation and monitor.
//
// Contrast (WCAG 2.2), checked against Fusion, Windows and macOS windows:
// error, own and resent are text colours and reach 4.5:1 on their side; busy and tx
// are lamp fills under black text (9.4:1, 5.4:1) and meter fills; good is a
// meter fill (3:1 is enough). LAMP_OFF, a lamp's text and border while it is
// unlit, is 3.1:1 or more on light and dark windows.
#pragma once

#include <QColor>
#include <QPalette>

namespace data2g::gui::colors {

inline bool dark_background(const QPalette& p) { return p.color(QPalette::Window).lightness() < 128; }

inline QColor busy() { return QColor(0xe6, 0xa0, 0x1e); }  // the BUSY lamp; a level near the top
inline QColor tx() { return QColor(0xf0, 0x3c, 0x3c); }    // the TX lamp; CLIP; a clipping level
inline QColor own(bool dark) { return dark ? QColor(0xf0, 0xa0, 0x40) : QColor(0x9a, 0x52, 0x00); }   // our transmissions in the monitor
inline QColor resent() { return QColor(0x8c, 0x8c, 0x8c); }  // data sent again, on the monitor's black only
inline QColor error(bool dark) { return dark ? QColor(0xff, 0x7a, 0x7a) : QColor(0xc0, 0x30, 0x30); }  // errors; Audio counters above zero
inline QColor good(bool dark) { return dark ? QColor(0x3c, 0xb4, 0x4b) : QColor(0x2e, 0x7d, 0x32); }  // a level in range
inline QColor lamp_off() { return QColor(0x80, 0x80, 0x80); }

}  // namespace data2g::gui::colors
