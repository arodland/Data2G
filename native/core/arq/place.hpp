// data2g/arq/place.py (FM, normative): where my peer should put its data: the band, tilt, level and symbol of movable::, chosen by the receiver
// from what it hears (docs/fm-adaptive.md). Place is the request (T_PLACE); Path one direction's model, kept by its receiver.
#pragma once

#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "arq/frames.hpp"
#include "movable/movable.hpp"

namespace data2g::arq::probe {
struct Analysis;
}

namespace data2g::arq::place {

inline constexpr std::array<double, 3> TILTS = {-3.0, 0.0, 3.0};               // dB an octave
inline constexpr std::array<double, 5> BACKOFFS = {0.0, 1.5, 3.0, 5.0, 8.0};  // dB
inline constexpr int BANDS_NONE = 63;
inline constexpr double FADING_SPREAD_DB = 1.0, W_OVER_DB = 1.2;

struct Place {
    int low = 450, top = 2750;
    movable::Symbol symbol = movable::Symbol::fast;
    double tilt = 0.0, back = 0.0;
    bool operator==(const Place&) const = default;
    movable::Layout layout(std::string_view code) const { return movable::layout(low, top, symbol, code); }
    double level_db() const;  // of the data against a unit-rms baseline burst
    std::string str() const;
};
Place plain(int cap);
Bytes pack(const std::optional<Place>& place, bool sound = false, bool late = false, bool known = false);
struct Request {
    std::optional<Place> place;
    bool sound = false, late = false, known = false;
};
Request unpack(ByteView b);  // throws std::invalid_argument if short
double seconds(const std::optional<Place>& place, std::string_view code, int n_cw);
std::string_view short_step(const Place& place, std::string_view code, int n_cw);

class Path {
public:
    static Path guess(double snr_est);
    static Path heard(const probe::Analysis& a);

    std::vector<double> snr_db(const Place& p) const;
    double snr_w() const;
    std::optional<Place> choose(bool fading, double most_hz = std::numeric_limits<double>::infinity()) const;
    void burst(const Place& p, std::span<const double> snr_db, bool steady);
    void ordinary(double snr_est, bool steady = true);
    double odds(std::string_view code, const Place& p, bool fading, double boost_db = 0.0) const;
    std::array<double, 4> mi(const Place& p) const;  // CONSTS order
    std::string str() const;

    std::vector<double> density;             // dB-Hz at the probe's tones
    std::vector<double> levels, distortion;  // dB from a unit-rms burst, rising; over the signal there, a ratio
    bool sounded = false;
    double shift = 0.0, worse = 1.0, roof = std::numeric_limits<double>::infinity();
    std::optional<Place> used;

private:
    std::vector<double> snr(const Place& p) const;  // a ratio
    double rate(const Place& p, bool fading) const;
    void move(double db, bool steady);
};

}  // namespace data2g::arq::place
