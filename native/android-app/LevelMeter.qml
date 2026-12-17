import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

// The input level as a bar in dBFS (SSTVAE's LevelMeter): linear would
// squash everything an operator tunes by into the leftmost pixels. Three
// zones: too quiet (amber), good (green, deliberately wide), clipping (red),
// in the colours of docs/ui-guidelines.md section 5. The words beside the
// bar, not over it: over the fill they lost their contrast.
RowLayout {
    id: root
    spacing: 8

    property real peak: 0.0  // 0..1 linear

    readonly property real floorDb: -60
    readonly property real db: peak > 0 ? 20 * Math.log(peak) / Math.LN10 : floorDb
    readonly property real frac: Math.max(0, Math.min(1, (db - floorDb) / (0 - floorDb)))
    readonly property string words: peak <= 0 ? qsTr("No audio")
        : (db > -3 ? qsTr("Too loud") : db > -30 ? qsTr("Level good") : qsTr("Quiet")) + "  " + qsTr("%1 dBFS").arg(db.toFixed(0))

    Item {
        id: bar
        Layout.fillWidth: true
        Layout.preferredHeight: 14
        function xFor(d) { return width * Math.max(0, (d - root.floorDb) / (0 - root.floorDb)) }

        Rectangle {
            anchors.fill: parent
            radius: 3
            color: Colors.dark ? "#26ffffff" : "#14000000"  // Qt colours are #AARRGGBB
            border.color: Colors.dark ? "#40ffffff" : "#30000000"
        }
        Rectangle {  // the good band, behind the bar
            x: bar.xFor(-30)
            width: bar.xFor(-6) - x
            height: parent.height
            color: Colors.dark ? "#303cb44b" : "#202e7d32"
        }
        Rectangle {
            x: 1; y: 1
            height: parent.height - 2
            width: Math.max(0, root.frac * (parent.width - 2))
            radius: 2
            color: root.db > -3 ? Colors.tx : root.db > -30 ? Colors.good : Colors.busy
            Behavior on width { NumberAnimation { duration: 80 } }
        }
    }
    Label {
        text: root.words
        font.pixelSize: ApplicationWindow.window ? ApplicationWindow.window.smallPixels : 12
    }
}
