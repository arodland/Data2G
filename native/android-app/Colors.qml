pragma Singleton
import QtQuick

// The semantic colours of docs/ui-guidelines.md section 5, as the GUI's
// gui/colors.hpp and the web page's: the only colours the app picks itself.
// Dark or light as the system is, which the Material theme follows too
// (qtquickcontrols2.conf). error and busyText are text colours (4.5:1 on their
// side); busy and tx are lamp fills under black text; good is a meter fill.
QtObject {
    readonly property bool dark: Application.styleHints.colorScheme === Qt.ColorScheme.Dark

    readonly property color busy: "#e6a01e"
    readonly property color busyText: dark ? "#e6a01e" : "#8f5f00"  // amber as text: the lamp's is 2.2:1 on light
    readonly property color tx: "#f03c3c"
    readonly property color error: dark ? "#ff7a7a" : "#c03030"
    readonly property color good: dark ? "#3cb44b" : "#2e7d32"
    readonly property color lampOff: "#808080"  // an unlit lamp's text and border: 3.1:1 or more either side
}
