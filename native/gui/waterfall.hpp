// Scrolling spectrum of the 8 kHz RX input (and our TX audio while we transmit,
// in its own colours), with the input level meter down
// its right edge. Lifted from SSTVAE's gui/waterfall.{hpp,cpp}: the backing
// image is kept exactly the widget's size in device pixels so the painter
// never rescales it (rows would shimmer), spectra are reduced to the width
// when computed (peak-hold when shrinking), and the CLIP marker latches
// until the meter is clicked. Changed for Data2G: 0-4 kHz (the whole 8 kHz
// input), no band caption, and a row only when new audio has arrived (the
// engine reads 0.1 s blocks), read through a callback instead of a ring.
// It takes keyboard focus (a ring shows it): the menu key or Shift+F10 asks
// for its context menu, as a right-click does. For screen readers its
// accessible description carries the receive level and CLIP as text.
#pragma once

#include <QImage>
#include <QWidget>

#include <cstdint>
#include <functional>
#include <vector>
#include <cstddef>
#include <utility>

class QTimer;

namespace data2g::gui {

class Waterfall : public QWidget {
    Q_OBJECT

public:
    // The newest n samples, how many have been read in all, and whether the
    // newest block is our own TX audio (drawn in TX colours, kept off the meter).
    using Source = std::function<std::vector<double>(std::size_t n, std::uint64_t* total, bool* tx)>;

    explicit Waterfall(QWidget* parent = nullptr, int fps = 10);

    QSize sizeHint() const override { return {560, 160}; }
    void set_source(Source s) { source_ = std::move(s); }
    double peak() const { return peak_; }
    bool clip_latched() const { return clip_latched_; }
    void clear_clip();
    void set_fps(int fps);  // the frame timer's rate; rows still come only with new audio

public Q_SLOTS:
    void tick();  // a slot so a test can drive a frame directly

protected:
    void paintEvent(QPaintEvent* event) override;
    void resizeEvent(QResizeEvent* event) override;
    void mousePressEvent(QMouseEvent* event) override;
    void keyPressEvent(QKeyEvent* event) override;
    void focusInEvent(QFocusEvent* event) override;
    void focusOutEvent(QFocusEvent* event) override;

private:
    void ensure_image();
    void draw_grid(QPainter& painter);
    void draw_level_meter(QPainter& painter);
    void describe();  // the accessible description, from the level and CLIP

    QTimer* timer_;
    Source source_;
    std::uint64_t seen_ = 0;
    QImage image_;
    double peak_ = 0.0;
    bool clipping_ = false, clip_latched_ = false;
};

}  // namespace data2g::gui
