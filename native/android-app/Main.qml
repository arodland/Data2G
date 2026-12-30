import QtCore
import QtQuick
import QtQuick.Controls
import QtQuick.Controls.Material
import QtQuick.Layouts
import Data2G

// Two screens behind a bottom tab bar: the modem (waterfall, level, start and
// stop, activity log) and its settings (callsign, audio, rig).
ApplicationWindow {
    id: window
    visible: true
    title: "Data2G TNC"

    // Android's font size setting, which Qt's Material style doesn't apply
    // (tnc.hpp fontScale): on the window's font, so every control has it, and
    // small text as a share of that rather than in fixed pixels.
    property real fontScale: tnc.fontScale()
    readonly property int basePixels: 14  // the Material style's body text
    font.pixelSize: Math.round(basePixels * fontScale)
    readonly property int smallPixels: Math.round(font.pixelSize * 0.86)
    Connections {
        target: Qt.application
        function onStateChanged() { if (Qt.application.state === Qt.ApplicationActive) window.fontScale = tnc.fontScale() }
    }

    Tnc {
        id: tnc
        onError: function(message) {
            errorText.text = message
            errorDialog.open()
        }
    }
    RigSettings { id: rigSettings }

    // ---- screen reader announcements (docs/ui-guidelines.md section 3), as
    // the GUI's and the web UI's: "session" (the default) tells changes of the
    // status line's link state (Stopped included); "all" adds BUSY and TX,
    // which change every turn; "off" tells nothing. Nothing on the first state.
    Settings {
        id: prefs
        category: "screen_reader"
        property string announce: "session"
    }
    property string lastAnnouncement: ""  // what was last said: for a test
    property var said: null
    function announce(text) {
        if (prefs.announce === "off" || text === "") return
        lastAnnouncement = text
        pages.Accessible.announce(text)
    }
    function tell() {
        const now = { link: tnc.status.split(" · ")[0], busy: tnc.busy, tx: tnc.ptt }
        if (said) {
            const news = []
            if (now.link !== said.link) news.push(now.link)
            if (prefs.announce === "all") {
                if (now.busy !== said.busy) news.push(now.busy ? qsTr("BUSY on") : qsTr("BUSY off"))
                if (now.tx !== said.tx) news.push(now.tx ? qsTr("TX on") : qsTr("TX off"))
            }
            announce(news.join(". "))
        }
        said = now
    }
    Connections { target: tnc; function onChanged() { window.tell() } }
    Component.onCompleted: tell()

    component Lamp: Label {
        property bool lit
        property color litColor
        // Its state in its name, so a screen reader can look it up at any time,
        // whatever is announced (docs/ui-guidelines.md section 3).
        Accessible.name: (lit ? qsTr("%1: on") : qsTr("%1: off")).arg(text)
        font.bold: true
        horizontalAlignment: Text.AlignHCenter
        leftPadding: 8; rightPadding: 8; topPadding: 2; bottomPadding: 2
        color: lit ? qsTr("black") : Colors.lampOff
        background: Rectangle {
            radius: 3
            color: parent.lit ? parent.litColor : "transparent"
            border.color: parent.lit ? parent.litColor : Colors.lampOff
        }
    }

    // Back while the modem runs sends the app to the background: ending the
    // activity would end the process, and the modem with it. Stopped, Back
    // leaves as Android users expect.
    onClosing: function(close) {
        if (tnc.running) {
            tnc.moveToBackground()
            close.accepted = false
        }
    }

    // Edge-to-edge (targetSdk 35+): inset from the system bars ourselves.
    // A neutral surface in both themes, as the web UI's header: Material's own
    // toolbar colour (indigo, pale lavender in dark) put the grey of an unlit
    // lamp at 1.4:1 and the dark theme's white title at 2:1.
    header: ToolBar {
        topPadding: SafeArea.margins.top
        Material.foreground: Colors.dark ? qsTr("#e4e6ea") : "#1c1f24"
        background: Rectangle {
            implicitHeight: 48  // Material's toolbar height
            color: Colors.dark ? "#1f2228" : "#ffffff"
            Rectangle { anchors.bottom: parent.bottom; width: parent.width; height: 1; color: Colors.dark ? "#343841" : "#d5d8de" }
        }
        contentItem: RowLayout {
            Label {
                text: "Data2G TNC"
                font.bold: true
                font.pixelSize: Math.round(window.font.pixelSize * 1.3)
                Layout.leftMargin: 12
            }
            Item { Layout.fillWidth: true }
            // The lamps, as the other front ends': always there, lit with black
            // text on their colour, unlit grey (docs/ui-guidelines.md section 5).
            Lamp { text: qsTr("BUSY"); lit: tnc.busy; litColor: Colors.busy }
            Lamp { text: qsTr("TX"); lit: tnc.ptt; litColor: Colors.tx; Layout.rightMargin: 12 }
        }
    }

    footer: TabBar {
        id: tabs
        bottomPadding: SafeArea.margins.bottom
        TabButton { text: qsTr("Modem") }
        TabButton { text: qsTr("Settings") }
    }

    StackLayout {
        id: pages
        anchors.fill: parent
        currentIndex: tabs.currentIndex

        // ---- Modem
        ColumnLayout {
            spacing: 6

            Waterfall {
                id: waterfall
                // A picture: named, and described with what an operator acts on from it.
                Accessible.role: Accessible.Graphic
                Accessible.name: qsTr("Waterfall")
                Accessible.description: qsTr("The receive spectrum, 0 to 4 kHz, newest at the top. %1").arg(level.words)
                Layout.fillWidth: true
                Layout.preferredHeight: window.height * 0.3
            }
            LevelMeter {
                id: level
                Layout.fillWidth: true
                Layout.leftMargin: 12
                Layout.rightMargin: 12
                peak: waterfall.peak
            }
            RowLayout {
                Layout.fillWidth: true
                Layout.leftMargin: 12
                Layout.rightMargin: 12
                Button {
                    text: tnc.starting ? qsTr("Starting…") : tnc.running ? qsTr("Stop") : qsTr("Start")
                    enabled: !tnc.starting
                    highlighted: !tnc.running
                    onClicked: tnc.running ? tnc.stop() : tnc.start()
                }
                Label {
                    Layout.fillWidth: true
                    text: tnc.status
                    wrapMode: Text.Wrap
                }
            }
            Label {
                Layout.leftMargin: 12
                text: tnc.frequency
                visible: text !== ""
                font.pixelSize: Math.round(window.font.pixelSize * 1.15)
            }
            Label {
                Layout.fillWidth: true
                Layout.leftMargin: 12
                Layout.rightMargin: 12
                text: tnc.counters
                visible: text !== ""
                color: Colors.error
                font.pixelSize: window.smallPixels
                wrapMode: Text.Wrap
            }

            RowLayout {
                Layout.fillWidth: true
                Layout.leftMargin: 12
                Layout.rightMargin: 12
                Label { text: qsTr("Log"); font.bold: true; Layout.fillWidth: true }
                ToolButton { text: qsTr("Share"); onClicked: tnc.shareLog() }
                ToolButton { text: qsTr("Clear"); onClicked: tnc.clearLog() }
            }
            ListView {
                id: log
                Layout.fillWidth: true
                Layout.fillHeight: true
                Layout.leftMargin: 12
                Layout.rightMargin: 12
                clip: true
                // Appended to, never replaced: a new model would reset the scroll position.
                model: ListModel { id: logModel }
                ScrollBar.vertical: ScrollBar {}
                delegate: Label {
                    required property string line
                    width: log.width
                    text: line
                    font.family: "monospace"
                    font.pixelSize: window.smallPixels
                    wrapMode: Text.WrapAnywhere
                    color: line.indexOf(" ERROR: ") >= 0 ? Colors.error
                         : line.indexOf(" WARNING: ") >= 0 ? Colors.busyText : Material.foreground  // palette.text stays dark in the dark theme
                }

                // Follow new lines while at the bottom. Decided by where the user left
                // the view, not by atYEnd when a line lands: the line has already
                // grown the content by then, so the view no longer reads as at the end.
                property bool follow: true
                onMovementEnded: follow = atYEnd

                function add(lines) {
                    for (const l of lines) logModel.append({ line: l })
                    if (logModel.count > 500) logModel.remove(0, logModel.count - 500)
                    if (follow) Qt.callLater(positionViewAtEnd)
                }
                Component.onCompleted: add(tnc.logLines())
                Connections {
                    target: tnc
                    function onLogAppended(lines) { log.add(lines) }
                    function onLogCleared() {
                        logModel.clear()
                        log.follow = true
                    }
                }
            }
        }

        // ---- Settings
        ScrollView {
            id: settingsView
            contentWidth: availableWidth

            ColumnLayout {
                width: settingsView.availableWidth - 24
                x: 12
                spacing: 8

                Label {
                    Layout.fillWidth: true
                    Layout.topMargin: 8
                    text: qsTr("Changes take effect the next time the modem starts.")
                    visible: tnc.running
                    wrapMode: Text.Wrap
                    color: Colors.busyText
                }

                Label { text: qsTr("Station"); font.bold: true; Layout.topMargin: 8 }
                Label { id: callsignLabel; text: qsTr("Callsign") }
                TextField {
                    Accessible.name: callsignLabel.text
                    Layout.fillWidth: true
                    text: tnc.callsign
                    inputMethodHints: Qt.ImhUppercaseOnly | Qt.ImhNoPredictiveText
                    onTextEdited: tnc.callsign = text
                }

                Label { text: qsTr("Audio"); font.bold: true; Layout.topMargin: 12 }
                Label { id: inputLabel; text: qsTr("Input (from the radio)") }
                ComboBox {
                    Accessible.name: inputLabel.text
                    Layout.fillWidth: true
                    model: tnc.inputDevices
                    function sync() { currentIndex = Math.max(0, model.indexOf(tnc.inputDevice)) }
                    Component.onCompleted: sync()
                    onModelChanged: sync()
                    onActivated: tnc.inputDevice = currentText
                }
                Label { id: outputLabel; text: qsTr("Output (to the radio)") }
                ComboBox {
                    Accessible.name: outputLabel.text
                    Layout.fillWidth: true
                    model: tnc.outputDevices
                    function sync() { currentIndex = Math.max(0, model.indexOf(tnc.outputDevice)) }
                    Component.onCompleted: sync()
                    onModelChanged: sync()
                    onActivated: tnc.outputDevice = currentText
                }
                Button { text: qsTr("Refresh devices"); onClicked: tnc.refreshDevices() }
                Label { id: txLevelLabel; text: qsTr("Transmit level: %1 dB").arg(tnc.txLevelDb.toFixed(0)) }
                Slider {
                    Accessible.name: txLevelLabel.text
                    Accessible.description: txLevelHint.text
                    Layout.fillWidth: true
                    from: -30; to: 0; stepSize: 1
                    value: tnc.txLevelDb
                    onMoved: tnc.txLevelDb = value
                }
                Label {
                    id: txLevelHint
                    Layout.fillWidth: true
                    wrapMode: Text.Wrap
                    font.pixelSize: window.smallPixels
                    text: qsTr("Set the radio's input so the transmit level here stays near 0 dB "
                               + "without ALC action. The receive level is good anywhere in the green.")
                }

                Label { text: qsTr("Broadcast"); font.bold: true; Layout.topMargin: 12 }
                Label { id: broadcastLabel; text: qsTr("Broadcast mode") }
                ComboBox {
                    Accessible.name: broadcastLabel.text
                    Accessible.description: broadcastHint.text
                    id: broadcastBox
                    Layout.fillWidth: true
                    textRole: "text"
                    valueRole: "value"
                    model: tnc.broadcastModes
                    Component.onCompleted: currentIndex = Math.max(0, indexOfValue(tnc.broadcastMode))
                    onActivated: tnc.broadcastMode = currentValue
                }
                Label {
                    id: broadcastHint
                    Layout.fillWidth: true
                    wrapMode: Text.Wrap
                    font.pixelSize: window.smallPixels
                    text: qsTr("The mode KISS frames go out in, until an application picks one with BCAST MODE. "
                               + "A slower, narrower mode reaches further; a faster one takes less air time.")
                }

                Label { text: qsTr("Rig control"); font.bold: true; Layout.topMargin: 12 }
                RigPane {
                    Layout.fillWidth: true
                    rig: rigSettings
                }

                Label { text: qsTr("Connecting an application"); font.bold: true; Layout.topMargin: 12 }
                Label {
                    Layout.fillWidth: true
                    wrapMode: Text.Wrap
                    // Whole sentences with placeholders, for translation (docs/ui-guidelines.md section 6).
                    text: (tnc.listenAll && tnc.addresses.length > 0
                           ? qsTr("KISS on port %1, VARA HF-style commands on port %2 (data on %3), at 127.0.0.1 "
                                  + "from this phone, or %4 from the network.").arg(tnc.addresses.join(qsTr(" or ")))
                           : qsTr("KISS on port %1, VARA HF-style commands on port %2 (data on %3), at 127.0.0.1 "
                                  + "from this phone."))
                          .arg(tnc.kissPort).arg(tnc.varaPort).arg(tnc.varaPort + 1)
                }
                Switch {
                    id: listenAllSwitch
                    // Fills the width and wraps its words: at a large font size its
                    // one line was wider than the phone, and widened the whole page.
                    Layout.fillWidth: true
                    text: qsTr("Accept connections from the network")
                    contentItem: Label {
                        text: listenAllSwitch.text
                        wrapMode: Text.Wrap
                        verticalAlignment: Text.AlignVCenter
                        leftPadding: listenAllSwitch.indicator.width + listenAllSwitch.spacing
                    }
                    checked: tnc.listenAll
                    onToggled: tnc.listenAll = checked
                    Accessible.name: text
                    Accessible.description: listenAllHint.text
                }
                Label {
                    id: listenAllHint
                    Layout.fillWidth: true
                    wrapMode: Text.Wrap
                    font.pixelSize: window.smallPixels
                    text: qsTr("Listens on every interface (0.0.0.0) instead of this phone only. Anyone "
                               + "who can reach the phone can then use the TNC, and transmit with your "
                               + "callsign: use it only on a network you trust.")
                }
                // The GUI's Main window group, as a phone has it.
                Label { text: qsTr("Modem screen"); font.bold: true; Layout.topMargin: 12 }
                Label { id: announceLabel; text: qsTr("Screen reader announcements") }
                ComboBox {
                    Layout.fillWidth: true
                    Accessible.name: announceLabel.text
                    Accessible.description: announceHint.text
                    textRole: "text"
                    valueRole: "value"
                    model: [
                        { text: qsTr("Off"), value: "off" },
                        { text: qsTr("Session and errors"), value: "session" },
                        { text: qsTr("Session, errors, BUSY and TX"), value: "all" }
                    ]
                    Component.onCompleted: currentIndex = Math.max(0, indexOfValue(prefs.announce))
                    onActivated: prefs.announce = currentValue
                }
                Label {
                    id: announceHint
                    Layout.fillWidth: true
                    wrapMode: Text.Wrap
                    font.pixelSize: window.smallPixels
                    text: qsTr("What a screen reader is told as it happens. BUSY and TX change every turn.")
                }
                Label {
                    Layout.fillWidth: true
                    Layout.bottomMargin: 16
                    font.pixelSize: window.smallPixels
                    text: qsTr("Data2G %1").arg(Application.version)
                }
            }
        }
    }

    Dialog {
        id: errorDialog
        parent: Overlay.overlay
        anchors.centerIn: parent
        width: Math.min(parent ? parent.width - 48 : 300, 420)
        modal: true
        title: "Data2G TNC"
        standardButtons: Dialog.Ok
        Label {
            id: errorText
            width: parent.width
            wrapMode: Text.Wrap
        }
    }
}
