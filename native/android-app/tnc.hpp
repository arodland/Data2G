// The modem, as QML sees it: its state, the station settings, and the
// activity log. A view owning nothing (modem.hpp has the modem): every
// property is read on demand, so a view made after a rotation, or after the
// activity came back from the background, shows what one there all along would.
//
// Start and Stop go through TncService, never straight to the Modem.
// Settings are saved at once and take effect at the next start.
#pragma once

#include <QObject>
#include <QString>
#include <QStringList>
#include <QTimer>
#include <QVariantList>
#include <QtQml/qqmlregistration.h>

#include <cstdint>

class Tnc : public QObject {
    Q_OBJECT
    QML_ELEMENT

    Q_PROPERTY(bool running READ running NOTIFY changed)    // or starting
    Q_PROPERTY(bool starting READ starting NOTIFY changed)
    Q_PROPERTY(QString status READ status NOTIFY changed)
    Q_PROPERTY(bool ptt READ ptt NOTIFY changed)
    Q_PROPERTY(bool busy READ busy NOTIFY changed)
    Q_PROPERTY(QString frequency READ frequency NOTIFY changed)  // the dial, when the rig is polled
    Q_PROPERTY(QString counters READ counters NOTIFY changed)    // audio trouble; empty when there is none

    Q_PROPERTY(QString callsign READ callsign WRITE setCallsign NOTIFY settingsChanged)
    Q_PROPERTY(QStringList inputDevices READ inputDevices NOTIFY devicesChanged)
    Q_PROPERTY(QStringList outputDevices READ outputDevices NOTIFY devicesChanged)
    // A name from the lists above; SYSTEM_DEFAULT for the platform's choice.
    Q_PROPERTY(QString inputDevice READ inputDevice WRITE setInputDevice NOTIFY settingsChanged)
    Q_PROPERTY(QString outputDevice READ outputDevice WRITE setOutputDevice NOTIFY settingsChanged)
    Q_PROPERTY(double txLevelDb READ txLevelDb WRITE setTxLevelDb NOTIFY settingsChanged)  // -30..0
    Q_PROPERTY(int kissPort READ kissPort CONSTANT)
    Q_PROPERTY(int varaPort READ varaPort CONSTANT)
    // The KISS and VARA ports on 0.0.0.0 (every interface) rather than 127.0.0.1. Off by default.
    Q_PROPERTY(bool listenAll READ listenAll WRITE setListenAll NOTIFY settingsChanged)
    // The mode KISS frames go out in until a client sets one (BCAST MODE): a
    // mode name, or "" for the host's own. broadcastModes: {text, value} rows,
    // "" first, then the data modes within the KISS bandwidth, narrowest first.
    Q_PROPERTY(QString broadcastMode READ broadcastMode WRITE setBroadcastMode NOTIFY settingsChanged)
    Q_PROPERTY(QVariantList broadcastModes READ broadcastModes CONSTANT)
    // This phone's IPv4 addresses, for a client elsewhere on the network.
    Q_PROPERTY(QStringList addresses READ addresses NOTIFY settingsChanged)

public:
    explicit Tnc(QObject* parent = nullptr);

    bool running() const;
    bool starting() const;
    QString status() const;
    bool ptt() const;
    bool busy() const;
    QString frequency() const;
    QString counters() const;

    QString callsign() const;
    void setCallsign(const QString& c);
    QStringList inputDevices() const { return inputs_; }
    QStringList outputDevices() const { return outputs_; }
    QString inputDevice() const;
    void setInputDevice(const QString& d);
    QString outputDevice() const;
    void setOutputDevice(const QString& d);
    double txLevelDb() const;
    void setTxLevelDb(double db);
    int kissPort() const;
    int varaPort() const;
    bool listenAll() const;
    void setListenAll(bool on);
    QString broadcastMode() const;
    void setBroadcastMode(const QString& mode);
    QVariantList broadcastModes() const;
    QStringList addresses() const;

    // The activity log so far, newest last. Lines added after this arrive by
    // logAppended, so a view can append rather than rebuild (which would reset its scroll).
    Q_INVOKABLE QStringList logLines() const { return log_; }

    // Asks for the microphone (and notifications), then TncService.
    Q_INVOKABLE void start();
    Q_INVOKABLE void stop();
    Q_INVOKABLE void refreshDevices();
    Q_INVOKABLE void clearLog();  // the screen's; the log files stay
    // Android's share sheet with the log files as one text file.
    Q_INVOKABLE void shareLog();
    // Back while running: the task goes to the background (Background.java),
    // since ending the activity ends the process, and the modem with it.
    Q_INVOKABLE void moveToBackground();
    // Android's font size setting (Configuration.fontScale), 1 by default. Qt's
    // Material style sizes its fonts in pixels and applies none of it (Qt 6.11:
    // qquickmaterialtheme.cpp, and nothing in the Android platform plugin), so
    // Main.qml scales the window's font by it. Read again as the app returns
    // to the front: Qt keeps the activity when the setting changes.
    Q_INVOKABLE double fontScale() const;

Q_SIGNALS:
    void changed();
    void settingsChanged();
    void devicesChanged();
    void logAppended(const QStringList& lines);
    void logCleared();
    void error(const QString& message);

private:
    void start_service();

    QStringList inputs_, outputs_;
    QStringList log_;
    std::uint64_t log_seen_ = 0;
    QTimer poll_;
};
