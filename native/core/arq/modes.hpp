// data2g/arq/modes.py: every mode the ARQ can use, the frozen OFDM ladder
// (config::SUBMODES), the CPM data modes (tables::CPM_SPECS) and, on HF, the 2400 Hz
// single-carrier modes, with what differs
// by family.
#pragma once

#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "generated/config.hpp"
#include "tables/singlecarrier.hpp"
#include "tables/tables.hpp"

namespace data2g::codes {
struct Spec;
}

namespace data2g::arq {

struct Mode {
    std::string_view name, band;  // band: an OFDM or single-carrier band or a CPM grid
    const config::Submode* ofdm = nullptr;
    const tables::CpmSpec* cpm = nullptr;
    const tables::ScMode* single = nullptr;
    bool is_cpm() const { return cpm != nullptr; }
    bool is_single() const { return single != nullptr; }
};

bool is_movable(const Mode& m);  // one of FM's codes, whose data go on a movable band (movable::)
std::span<const Mode> modes();  // MODES' order
const Mode* mode(std::string_view name);  // nullptr: no such mode
const Mode& mode_at(std::string_view name);  // throws std::out_of_range

// front: an OFDM burst carries the universal front (front.hpp), as it does but in a CAP_NOFRONT session.
// A movable one: on the band of cap `cap` that no receiver asked for (movable::plain); in a session, place::seconds.
double burst_seconds(const Mode& m, int n_cw, bool dup = false, bool front = true, int cap = 2);
bool keeps_front(const Mode& m);  // its bursts have their front even toward a CAP_NOFRONT peer (HF)
int max_slots(const Mode& m);  // the codewords a header can announce
const codes::Spec& code(const Mode& m);  // its data codewords'
int payload_bytes(const Mode& m);
int ctl_payload_bytes(const Mode& m);  // its control codeword's (CPM: the grid's short one)
int max_ctl(const Mode& m);
int min_cw(const Mode& m, bool data);
int rv_cycle(const Mode& m);
double mother_blocks(const Mode& m);  // buffer_len / soft_len, for HARQ slice MI

// Bandwidth: a cap code (a session's, KISS's) and what each mode occupies.
int cap_hz(int cap);  // CAP_HZ; throws for an unknown cap
std::string bw_name(int cap);  // BW_NAME, VARA's name for it (500, 1200, 2300); throws for an unknown cap
double width_hz(const Mode& m);
bool selectable(const Mode& m);  // modes.py SELECTABLE: the ARQ may choose it and name it on air
std::string_view single_band(int cap);  // singlecarrier's band that a session or port of this cap has
std::vector<const Mode*> allowed(int cap);  // within the cap, MODES' order (policy.py allowed)

// Mode numbers, as T_REPLY, T_REC_EXT and broadcast reports have them in every session: modes.py RECOMMEND_TABLE's
// index, ordered on HF to maximize nods' +-2 step, then single carrier from 64.
inline constexpr int REC_EXT = 63;  // sentinel in Core::recommend: read the mode number from T_REC_EXT TLV
int encode(std::string_view submode);  // throws for an unknown mode
const Mode* decode(int rec);           // nullptr: no such mode
// Core::recommend's 6 bits for a mode number, and back: the number itself, or with `single` (CAP_SINGLE agreed) its place
// in the cap's own table (modes.py SINGLE_TABLES). REC_EXT: not in it.
int rec_code(int rec, int cap, bool single);
int rec_number(int code, int cap, bool single);

}  // namespace data2g::arq
