import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

// Rig control settings (SSTVAE's rig screen, settings only): the modem opens
// the rig when it starts, so there is no Connect button here.
ColumnLayout {
    id: pane
    spacing: 8

    required property var rig

    // USB devices come and go with the cable: re-list whenever this shows.
    onVisibleChanged: if (visible) rig.refreshDevices()

    // Visible help: the normal text colour (dimmed text fails contrast), a
    // little smaller than the window's font, so it follows Android's font size.
    component Hint: Label {
        font.pixelSize: ApplicationWindow.window ? ApplicationWindow.window.smallPixels : 12
        Layout.fillWidth: true
        wrapMode: Text.Wrap
    }

    // Keying first, since it decides what else is needed: VOX nothing, a control
    // line only the USB serial device (the radio None: no CAT, as on the
    // desktop's rig::MODEL_NONE), CAT a connection and a radio model.
    readonly property bool cat: rig.keying === "cat"
    readonly property bool line: rig.keying === "dtr" || rig.keying === "rts"

    Label { id: keyingLabel; text: qsTr("Keyed by") }
    ComboBox {
        id: keyingBox
        Accessible.name: keyingLabel.text
        Accessible.description: keyingHint.text
        Layout.fillWidth: true
        model: ["vox", "cat", "dtr", "rts"]
        function label(v) {
            switch (v) {
            case "vox": return qsTr("None (VOX or the application)")
            case "cat": return qsTr("CAT command")
            case "dtr": return qsTr("DTR line (USB serial)")
            case "rts": return qsTr("RTS line (USB serial)")
            }
            return v
        }
        displayText: label(currentValue !== undefined ? currentValue : pane.rig.keying)
        delegate: ItemDelegate {
            required property var modelData
            required property int index
            width: keyingBox.width
            text: keyingBox.label(modelData)
            highlighted: keyingBox.highlightedIndex === index
        }
        Component.onCompleted: currentIndex = Math.max(0, model.indexOf(pane.rig.keying))
        onActivated: pane.rig.keying = currentValue
    }
    Hint {
        id: keyingHint
        text: pane.cat ? qsTr("A command keys the radio, over USB serial, Bluetooth or the network.")
            : pane.line ? qsTr("A serial control line keys the radio, as most interface cables do. Only the "
                               + "cable's USB serial device is needed; choose a radio as well only for CAT.")
            : qsTr("Data2G doesn't key the radio. Its VOX keys it on the transmit audio, or the "
                   + "application keys it on PTT ON and PTT OFF.")
    }
    ComboBox {
        id: otherLineBox
        Accessible.name: displayText
        Layout.fillWidth: true
        visible: pane.line
        readonly property string line: pane.rig.keying === "dtr" ? "RTS" : "DTR"  // the line's name: not translated
        model: ["default", "high", "low"]
        displayText: qsTr("%1 while connected: %2").arg(line)
                     .arg(currentValue === "high" ? qsTr("held high") : currentValue === "low" ? qsTr("held low") : qsTr("default (high)"))
        delegate: ItemDelegate {
            required property var modelData
            required property int index
            width: otherLineBox.width
            text: modelData === "high" ? qsTr("Held high") : modelData === "low" ? qsTr("Held low") : qsTr("Default (high)")
            highlighted: otherLineBox.highlightedIndex === index
        }
        function sync() { currentIndex = Math.max(0, model.indexOf(pane.rig.otherLine)) }
        Component.onCompleted: sync()
        onVisibleChanged: sync()
        onActivated: pane.rig.otherLine = currentValue
    }


    ColumnLayout {
        Layout.fillWidth: true
        spacing: 8
        visible: pane.rig.keying !== "vox"

        Label { id: connectionLabel; text: qsTr("Connection"); visible: pane.cat }
        ComboBox {
            Accessible.name: connectionLabel.text
            Layout.fillWidth: true
            visible: pane.cat
            textRole: "text"
            valueRole: "value"
            model: [
                { text: qsTr("USB serial"), value: "usb" },
                { text: qsTr("Bluetooth"), value: "bluetooth" },
                { text: qsTr("Network (rigctld or ser2net)"), value: "network" }
            ]
            function sync() { currentIndex = indexOfValue(pane.rig.connection) }
            Component.onCompleted: sync()
            onVisibleChanged: sync()  // line keying switches it to USB
            onActivated: pane.rig.connection = currentValue
        }

        // ---- a USB or Bluetooth device
        ColumnLayout {
            Layout.fillWidth: true
            spacing: 4
            visible: pane.rig.connection !== "network"

            Label { id: deviceLabel; text: qsTr("Device") }
            ComboBox {
                id: deviceCombo
                Accessible.name: deviceLabel.text
                Layout.fillWidth: true
                model: pane.rig.devices
                textRole: "label"
                valueRole: "id"
                // Empty, the popup would open as a blank strip of its own padding
                // over the box: nothing to choose, so it doesn't open. The hint
                // below says why.
                enabled: count > 0
                displayText: count > 0 ? currentText : qsTr("None found")
                // The index of a device isn't stable across a replug.
                function sync() { currentIndex = indexOfValue(pane.rig.device) }
                Component.onCompleted: sync()
                Connections {
                    target: pane.rig
                    function onDevicesChanged() { deviceCombo.sync() }
                }
                onActivated: pane.rig.device = currentValue
                delegate: ItemDelegate {
                    id: deviceItem
                    required property var modelData
                    required property int index
                    width: deviceCombo.width
                    highlighted: deviceCombo.highlightedIndex === index
                    contentItem: Label { text: deviceItem.modelData.label; wrapMode: Text.Wrap }
                }
            }
            RowLayout {
                Button { text: qsTr("Refresh"); onClicked: pane.rig.refreshDevices() }
                Button {
                    text: qsTr("Grant access")
                    // Bluetooth asks for the permission to list at all, before any device.
                    visible: !pane.rig.devicePermitted
                             && (pane.rig.device !== "" || (pane.rig.connection === "bluetooth" && !pane.rig.bluetoothReady))
                    onClicked: pane.rig.requestPermission()
                }
            }
            Hint {
                text: pane.rig.connection === "bluetooth" && !pane.rig.bluetoothReady
                      ? qsTr("Android needs Bluetooth access before paired radios can be listed.")
                      : pane.rig.devices.length === 0
                        ? (pane.rig.connection === "bluetooth"
                           ? qsTr("No paired radios. Pair the radio in Android's Bluetooth settings first.")
                           : qsTr("Nothing plugged in. Connect the radio or its serial adapter, then Refresh."))
                        : pane.rig.devicePermitted ? ""
                        : qsTr("Android needs permission before this device can be opened.")
                visible: text !== ""
            }

            // The serial speed is CAT's: line keying with no radio chosen doesn't care.
            Label { id: speedLabel; text: qsTr("Speed"); visible: pane.rig.connection === "usb" && (pane.cat || pane.rig.model !== 0) }
            ComboBox {
                Accessible.name: speedLabel.text
                Layout.fillWidth: true
                visible: pane.rig.connection === "usb" && (pane.cat || pane.rig.model !== 0)
                model: [qsTr("Default"), "1200", "2400", "4800", "9600", "19200", "38400", "57600", "115200"]
                Component.onCompleted: currentIndex = pane.rig.baud === 0 ? 0 : Math.max(0, model.indexOf(String(pane.rig.baud)))
                onActivated: pane.rig.baud = currentIndex === 0 ? 0 : parseInt(currentText)
            }
        }

        // ---- or a host
        ColumnLayout {
            Layout.fillWidth: true
            spacing: 4
            visible: pane.rig.connection === "network"

            Label { id: hostLabel; text: qsTr("Host") }
            TextField {
                Accessible.name: hostLabel.text
                Layout.fillWidth: true
                text: pane.rig.host
                inputMethodHints: Qt.ImhNoAutoUppercase | Qt.ImhNoPredictiveText
                // Per keystroke: Back hides the keyboard without editingFinished.
                onTextEdited: pane.rig.host = text
            }
            Hint {
                text: qsTr("With the radio set to \"Hamlib NET rigctl\" this is a computer running "
                           + "rigctld. With a real radio chosen instead, it is a serial-over-network "
                           + "server such as ser2net. For example 192.168.1.10:4532; the port defaults to 4532.")
            }
        }

        Label { id: radioLabel; text: pane.cat ? qsTr("Radio") : qsTr("Radio (optional, for CAT)") }
        Button {
            Layout.fillWidth: true
            text: pane.rig.modelLabel
            Accessible.name: radioLabel.text + ": " + text
            onClicked: modelDialog.open()
        }
        ComboBox {
            id: pttAudioBox
            Accessible.name: displayText
            Layout.fillWidth: true
            visible: pane.rig.pttAudioSupported && pane.cat
            model: ["mic", "data"]
            displayText: currentValue === "data" ? qsTr("Transmit audio: data / rear input") : qsTr("Transmit audio: mic / front input")
            Component.onCompleted: currentIndex = Math.max(0, model.indexOf(pane.rig.pttAudio))
            onActivated: pane.rig.pttAudio = currentValue
        }

        Hint {
            text: pane.rig.error
            visible: text !== ""
            color: Colors.error
        }
    }
    // ---- the radio picker: a search box over Hamlib's several hundred rigs
    Dialog {
        id: modelDialog
        parent: Overlay.overlay
        anchors.centerIn: parent
        width: Math.min(parent ? parent.width - 24 : 320, 480)
        height: Math.min(parent ? parent.height - 80 : 400, 560)
        modal: true
        title: qsTr("Radio")
        standardButtons: Dialog.Cancel

        onOpened: {
            search.text = ""
            results.model = pane.rig.findModels("")
            search.forceActiveFocus()
        }

        ColumnLayout {
            anchors.fill: parent
            spacing: 8
            TextField {
                id: search
                Accessible.name: placeholderText
                Layout.fillWidth: true
                placeholderText: qsTr("Search: maker or model")
                inputMethodHints: Qt.ImhNoAutoUppercase | Qt.ImhNoPredictiveText
                onTextChanged: results.model = pane.rig.findModels(text)
            }
            ListView {
                id: results
                Layout.fillWidth: true
                Layout.fillHeight: true
                clip: true
                ScrollBar.vertical: ScrollBar {}
                delegate: ItemDelegate {
                    id: modelItem
                    required property var modelData
                    width: results.width
                    contentItem: Label { text: modelItem.modelData.label; wrapMode: Text.Wrap }
                    onClicked: {
                        pane.rig.model = modelItem.modelData.number
                        modelDialog.close()
                    }
                }
            }
        }
    }
}
