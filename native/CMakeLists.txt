# Native Data2G: C++20 core, a headless host and a Qt Widgets GUI.
#
# See native/README.md (the layout) and docs/native-port-plan.md (its
# history). The Python package stays the normative definition of the
# on-air format; everything here is checked against it.
#
#   tools/build_native.sh --test     # configure, build, ctest, pytest --native
#
# Options:
#   DATA2G_BUILD_PYMODULE  pybind11 module, so pytest can drive the C++ core
#   DATA2G_SANITIZE        ASan + UBSan
#   DATA2G_BUILD_QTAUDIO   AUTO/ON/OFF: data2g_audio (sound cards, either
#                          backend) and data2g-audio-check
#   DATA2G_AUDIO_BACKEND   miniaudio (the default; vendored in third_party/,
#                          needs no Qt Multimedia) or qt (Qt Multimedia).
#                          Android always gets its own (core/audio/android/)
#   DATA2G_BUILD_HOST      AUTO/ON/OFF: data2g-host (Qt Core + Network; sound
#                          cards when data2g_audio is built, PTT with RIG,
#                          TCI when Qt WebSockets is there)
#   DATA2G_BUILD_GUI       AUTO/ON/OFF: data2g-gui (Qt Widgets, Network and
#                          sound cards); ON fails naming what is missing
#   DATA2G_BUILD_RIG       data2g_rig (libhamlib, pinned: cmake/hamlib.cmake;
#                          DATA2G_HAMLIB_SYSTEM=ON takes pkg-config's). OFF
#                          still builds the rig controller and PTT keyer.
#   DATA2G_BUILD_TOOLS     the command-line tools on the core alone (monitor,
#                          replay, the benches). OFF where a program can't be
#                          built or run (iOS: packaging/apple).
#   DATA2G_BUILD_EMBED     data2g_embed (embed/): the modem as a library with
#                          a C ABI, for an application that owns audio and
#                          PTT (docs/EMBEDDING.md). No Qt. HF profile only.

cmake_minimum_required(VERSION 3.24)
# The release version (tools/bump_version.sh): x.y.z or x.y.z-(alpha|beta|rc)N.
# project() takes only the x.y.z, which is what goes where a platform wants
# numbers: the .exe's version block and the macOS bundle.
set(DATA2G_VERSION "1.0.1")
string(REGEX MATCH "^[0-9]+\\.[0-9]+\\.[0-9]+" _data2g_version_core "${DATA2G_VERSION}")
project(data2g_native VERSION ${_data2g_version_core} LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE RelWithDebInfo CACHE STRING "" FORCE)
endif()

option(DATA2G_BUILD_PYMODULE "Build the pybind11 module for pytest parity runs" ON)
option(DATA2G_SANITIZE "Build with AddressSanitizer and UBSan" OFF)
# On for a plain configure (CI); tools/build_native.sh turns it off unless --test.
option(DATA2G_BUILD_TESTS "Build the ctest executables" ON)
set(DATA2G_BUILD_QTAUDIO "AUTO" CACHE STRING "Build sound card audio (ON/OFF/AUTO)")
set_property(CACHE DATA2G_BUILD_QTAUDIO PROPERTY STRINGS ON OFF AUTO)
set(DATA2G_AUDIO_BACKEND "miniaudio" CACHE STRING "Sound card backend (qt/miniaudio)")
set_property(CACHE DATA2G_AUDIO_BACKEND PROPERTY STRINGS qt miniaudio)
option(DATA2G_BUILD_RIG "Build libhamlib rig control" ON)
option(DATA2G_BUILD_TOOLS "Build the command-line tools on the core alone (monitor, replay, benches)" ON)
option(DATA2G_BUILD_EMBED "Build data2g_embed, the C ABI for embedding the modem (embed/)" ON)
set(DATA2G_BUILD_HOST "AUTO" CACHE STRING "Build the data2g-host app (ON/OFF/AUTO)")
set_property(CACHE DATA2G_BUILD_HOST PROPERTY STRINGS ON OFF AUTO)
set(DATA2G_BUILD_GUI "AUTO" CACHE STRING "Build the data2g-gui app (ON/OFF/AUTO)")
set_property(CACHE DATA2G_BUILD_GUI PROPERTY STRINGS ON OFF AUTO)

# Parity is checked to tight tolerances; fast-math would let the optimizer
# reassociate exactly the sums being compared. No contraction either: a * b + c
# must round twice, as numpy does, even where FMA exists (Clang contracts by
# default; GCC does in GNU mode; MSVC 2022 only with /fp:contract).
if(MSVC)
  add_compile_options(/fp:precise /W4)
else()
  add_compile_options(-fno-fast-math -ffp-contract=off -Wall -Wextra)
endif()

if(DATA2G_SANITIZE)
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -g)
  add_link_options(-fsanitize=address,undefined)
endif()
# ThreadSanitizer, for the ctests that run threads (pool, audio, engine):
#   cmake -S native -B native/build-tsan -G Ninja -DDATA2G_TSAN=ON -DDATA2G_BUILD_PYMODULE=OFF
option(DATA2G_TSAN "Build with ThreadSanitizer" OFF)
if(DATA2G_TSAN)
  add_compile_options(-fsanitize=thread -g)
  add_link_options(-fsanitize=thread)
endif()

# --- core: no Qt, no files to find at run time (tools/check_layering.py) ----
# Globbed so modules ported in parallel don't collide here. Device backends
# (core/*/qt/, core/*/android/, core/*/hamlib/, core/*/miniaudio/) are separate libraries and
# excluded.
file(GLOB_RECURSE DATA2G_CORE_SOURCES CONFIGURE_DEPENDS core/*.cpp)
list(FILTER DATA2G_CORE_SOURCES EXCLUDE REGEX "/core/[^/]+/(qt|android|hamlib|miniaudio)/")
# The rig bridge (core/rig/bridge.hpp) is POSIX sockets, and only Android needs
# it (Windows has COM ports); see bridge.cpp for why Winsock is not a header swap.
if(WIN32)
  list(FILTER DATA2G_CORE_SOURCES EXCLUDE REGEX "/core/rig/bridged?\\.cpp$")
endif()
# The radio service this build speaks (data2g/config.py PROFILE): hf, or fm (draft).
# Another profile's tables (profiles/<p>/generated/, the files that differ from
# HF's) replace core/generated/'s same-named sources, and its headers are found
# first. Python picks the same with DATA2G_PROFILE.
set(DATA2G_PROFILE "hf" CACHE STRING "Radio service profile (hf/fm)")
set_property(CACHE DATA2G_PROFILE PROPERTY STRINGS hf fm)
if(NOT DATA2G_PROFILE STREQUAL "hf")
  set(_profile_dir "${CMAKE_CURRENT_SOURCE_DIR}/profiles/${DATA2G_PROFILE}")
  if(NOT EXISTS "${_profile_dir}/generated/config.hpp")
    message(FATAL_ERROR "DATA2G_PROFILE=${DATA2G_PROFILE}: no ${_profile_dir}/generated (tools/gen_native_tables.py)")
  endif()
  file(GLOB _profile_sources CONFIGURE_DEPENDS "${_profile_dir}/generated/*.cpp")
  foreach(_src ${_profile_sources})
    get_filename_component(_name "${_src}" NAME)
    list(FILTER DATA2G_CORE_SOURCES EXCLUDE REGEX "/core/generated/${_name}$")
  endforeach()
  list(APPEND DATA2G_CORE_SOURCES ${_profile_sources})
endif()
add_library(data2g_core STATIC ${DATA2G_CORE_SOURCES})
if(NOT DATA2G_PROFILE STREQUAL "hf")
  target_include_directories(data2g_core BEFORE PUBLIC "${_profile_dir}")
endif()
target_include_directories(data2g_core PUBLIC core)
# The release version, pre-release suffix included: the host's VERSION reply and the About
# box. The .exe's version block and the macOS bundle get PROJECT_VERSION, its x.y.z.
target_compile_definitions(data2g_core PUBLIC DATA2G_VERSION="${DATA2G_VERSION}")
target_include_directories(data2g_core SYSTEM PUBLIC third_party/pocketfft)
find_package(Threads REQUIRED)
find_package(ZLIB)
if(NOT ZLIB_FOUND)  # Windows, Android: no system zlib
  list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
  include(zlib)
endif()
target_link_libraries(data2g_core PUBLIC Threads::Threads ZLIB::ZLIB)
# 32-bit ARM (armhf): GCC turns 64-bit std::atomic ops into libatomic calls.
include(CheckCXXSourceCompiles)
check_cxx_source_compiles("#include <atomic>
#include <cstdint>
std::atomic<std::uint64_t> x{0};
int main() { return static_cast<int>(x.fetch_add(1)); }" DATA2G_ATOMIC64_BUILTIN)
if(NOT DATA2G_ATOMIC64_BUILTIN)
  target_link_libraries(data2g_core PUBLIC atomic)
endif()
# CM108 PTT off Linux keys through the OS's HID API (core/rig/cm108_win.cpp, cm108_mac.cpp).
# IOHIDDevice is macOS. The iOS SDK's IOKit framework has no hid/ headers, so the
# embedding build (packaging/apple, CMAKE_SYSTEM_NAME=iOS) does not link it.
if(WIN32)
  target_link_libraries(data2g_core PUBLIC setupapi hid)
elseif(APPLE AND NOT IOS)
  target_link_libraries(data2g_core PUBLIC "-framework IOKit" "-framework CoreFoundation")
endif()
set_target_properties(data2g_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
# GCC's -O2 cost model (-fvect-cost-model=very-cheap) leaves hot inner loops
# scalar across FEC, DSP, equalization, acquisition and the outcome model;
# Clang and MSVC vectorize them at -O2. Optimization never reassociates
# without fast-math, so the results are the same bits.
set_source_files_properties(
  core/polar/polar.cpp
  core/arq/predictor.cpp
  core/arq/phy.cpp
  core/gfldpc/gfldpc.cpp
  core/ldpc/ldpc.cpp
  core/constellation/constellation.cpp
  core/cpm/cpm.cpp
  core/front/front.cpp
  core/modem/modem.cpp
  core/modem/scattered.cpp
  core/equalizer/equalizer.cpp
  core/waveform/sync.cpp
  core/waveform/ofdm.cpp
  core/waveform/dsp.cpp
  core/waveform/tx_stream.cpp
  core/dsp/dsp.cpp
  core/util/linalg.cpp
  PROPERTIES
  COMPILE_OPTIONS "$<$<AND:$<CXX_COMPILER_ID:GNU>,$<NOT:$<CONFIG:Debug>>>:-O3>")

# --- device backends -----------------------------------------------------------
# data2g_audio: audio/card.hpp's backend, miniaudio unless
# DATA2G_AUDIO_BACKEND=qt. The apps start a QCoreApplication either way (Qt
# Multimedia needs one), so Qt Core comes with it.
if(ANDROID)
  # AudioRecord/AudioTrack through JNI (core/audio/android/): the UNPROCESSED
  # source (no AGC) and USB device routing, neither of which Qt Multimedia
  # offers there. The Java half is staged into the app by android-app/.
  find_package(Qt6 6.8 COMPONENTS Core REQUIRED)
  add_library(data2g_audio STATIC core/audio/android/androidaudio.cpp)
  set_target_properties(data2g_audio PROPERTIES POSITION_INDEPENDENT_CODE ON)
  target_compile_definitions(data2g_audio PUBLIC DATA2G_AUDIO_ANDROID)
  target_link_libraries(data2g_audio PUBLIC data2g_core Qt6::Core PRIVATE android log)
  set(DATA2G_ANDROID_AUDIO_JAVA_DIR "${CMAKE_CURRENT_SOURCE_DIR}/core/audio/android/java" CACHE INTERNAL "")
  # USB and Bluetooth serial for the rig (core/rig/android/), over the bridge in data2g_core.
  add_library(data2g_rig_android STATIC core/rig/android/androidrig.cpp)
  set_target_properties(data2g_rig_android PROPERTIES POSITION_INDEPENDENT_CODE ON)
  target_link_libraries(data2g_rig_android PUBLIC data2g_core PRIVATE android log)
  set(DATA2G_ANDROID_RIG_JAVA_DIR "${CMAKE_CURRENT_SOURCE_DIR}/core/rig/android/java" CACHE INTERNAL "")
  set(DATA2G_ANDROID_USBSERIAL_JAVA_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/usb-serial-for-android/java" CACHE INTERNAL "")
  set(DATA2G_ANDROID_USBSERIAL_SHIM_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/usb-serial-for-android/shim" CACHE INTERNAL "")
  message(STATUS "Android audio and serial: ${ANDROID_ABI}")
elseif(DATA2G_BUILD_QTAUDIO STREQUAL "OFF")
elseif(DATA2G_AUDIO_BACKEND STREQUAL "miniaudio")
  # AUTO without Qt Core skips sound cards, as the qt backend does without
  # Qt Multimedia, so a core-only configure still works.
  find_package(Qt6 6.4 COMPONENTS Core QUIET)
  if(Qt6Core_FOUND)
    add_library(data2g_audio STATIC core/audio/miniaudio/maaudio.cpp)
    set_target_properties(data2g_audio PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_include_directories(data2g_audio SYSTEM PRIVATE third_party/miniaudio)
    target_compile_definitions(data2g_audio PUBLIC DATA2G_AUDIO_MINIAUDIO)
    target_link_libraries(data2g_audio PUBLIC data2g_core Qt6::Core PRIVATE ${CMAKE_DL_LIBS})
    message(STATUS "miniaudio audio")
  elseif(DATA2G_BUILD_QTAUDIO STREQUAL "ON")
    message(FATAL_ERROR "DATA2G_BUILD_QTAUDIO=ON but Qt6 Core (needed by the miniaudio backend) was not found")
  else()
    message(STATUS "Qt6 Core not found; building without sound card audio")
  endif()
elseif(NOT DATA2G_AUDIO_BACKEND STREQUAL "qt")
  message(FATAL_ERROR "DATA2G_AUDIO_BACKEND=${DATA2G_AUDIO_BACKEND}: want qt or miniaudio")
else()
  find_package(Qt6 6.4 COMPONENTS Core Multimedia QUIET)
  if(Qt6Multimedia_FOUND)
    add_library(data2g_audio STATIC core/audio/qt/qtaudio.cpp)
    set_target_properties(data2g_audio PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_link_libraries(data2g_audio PUBLIC data2g_core Qt6::Core Qt6::Multimedia)
    message(STATUS "Qt Multimedia audio: ${Qt6_VERSION}")
  elseif(DATA2G_BUILD_QTAUDIO STREQUAL "ON")
    message(FATAL_ERROR "DATA2G_BUILD_QTAUDIO=ON but Qt6 Multimedia was not found")
  else()
    message(STATUS "Qt6 Multimedia not found; building without sound card audio")
  endif()
endif()
if(DATA2G_BUILD_RIG)
  list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
  include(hamlib)
  add_library(data2g_rig STATIC core/rig/hamlib/hamlib.cpp)
  set_target_properties(data2g_rig PROPERTIES POSITION_INDEPENDENT_CODE ON)
  target_link_libraries(data2g_rig PUBLIC data2g_core PRIVATE data2g::hamlib)
  if(MSVC)
    # hamlib/rig.h includes <pthread.h> unconditionally and MSVC has none
    # (from SSTVAE). See the header for why a shim is safe here and what
    # keeps it so. SYSTEM, so it never shadows a real pthread.h elsewhere
    # and produces no warnings of its own.
    target_include_directories(data2g_rig SYSTEM PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/third_party/msvc-pthread)
  endif()
endif()

# --- apps ----------------------------------------------------------------------
# data2g_applog: the apps' log and quit signals (app/log.*, app/log_file.*). No Qt, so the
# core-only tools log as the host does.
add_library(data2g_applog STATIC app/log.cpp app/log_file.cpp)
target_include_directories(data2g_applog PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(data2g_applog PUBLIC data2g_core)

# The tools on the core alone (and data2g_audio, if built): no station.
# data2g-audio-check: the sound cards data2g_audio sees, and a loopback test.
if(TARGET data2g_audio)
  add_executable(data2g-audio-check apps/data2g_audio_check.cpp)
  target_link_libraries(data2g-audio-check PRIVATE data2g_audio)
endif()
if(DATA2G_BUILD_TOOLS)
  # data2g-monitor: receive only, every burst as a packet dump. A sound card
  # with data2g_audio; raw float32 input (--input-file) always.
  add_executable(data2g-monitor apps/data2g_monitor.cpp)
  target_link_libraries(data2g-monitor PRIVATE data2g_core)
  if(TARGET data2g_audio)
    target_link_libraries(data2g-monitor PRIVATE data2g_audio)
    target_compile_definitions(data2g-monitor PRIVATE DATA2G_HAVE_AUDIO)
  endif()
  # data2g-replay: a recording's receive audio through the engine, offline, for timing the receive path.
  add_executable(data2g-replay apps/data2g_replay.cpp)
  target_link_libraries(data2g-replay PRIVATE data2g_core data2g_applog)

  # data2g-bench-turn: two engines in real time over AWGN, the receiving station's turnaround on the air.
  add_executable(data2g-bench-turn apps/data2g_bench_turn.cpp)
  target_link_libraries(data2g-bench-turn PRIVATE data2g_core)

  # data2g-bench-rx: a burst's decode latency by stage (receive, soft bits, prepare, decodes), offline.
  add_executable(data2g-bench-rx apps/data2g_bench_rx.cpp)
  target_link_libraries(data2g-bench-rx PRIVATE data2g_core)

  # data2g-bench-tx: time to build the longest accepted burst's audio, per mode, RV 0 and half RV 1.
  add_executable(data2g-bench-tx apps/data2g_bench_tx.cpp)
  target_link_libraries(data2g-bench-tx PRIVATE data2g_core)
endif()

# data2g_embed: the modem for an application that owns audio and PTT (embed/, docs/EMBEDDING.md):
# an Engine and a Host stepped by the caller, behind a C ABI. The core and nothing else: no Qt,
# no sound card, no sockets, no thread of its own. The HF profile's only: its header says HF's
# sample rate and bandwidths, and a second profile's library would define the same symbols.
if(DATA2G_BUILD_EMBED AND DATA2G_PROFILE STREQUAL "hf")
  add_library(data2g_embed STATIC embed/modem.cpp embed/data2g_c.cpp)
  set_target_properties(data2g_embed PROPERTIES POSITION_INDEPENDENT_CODE ON)
  target_include_directories(data2g_embed PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/embed/include)
  target_link_libraries(data2g_embed PUBLIC data2g_core)
endif()

# data2g_station: the runtime both apps share (app/station.*, with its
# options, TCP servers and plot conversion beside it). Qt Core + Network,
# never Widgets.
if(NOT DATA2G_BUILD_HOST STREQUAL "OFF" OR NOT DATA2G_BUILD_GUI STREQUAL "OFF")
  find_package(Qt6 6.4 COMPONENTS Core Network QUIET)
  if(Qt6Network_FOUND)
    add_library(data2g_station STATIC app/station.cpp app/transmitter.cpp app/options.cpp app/settings.cpp app/log_dir.cpp app/web_password.cpp app/tcp_servers.cpp app/rx_plot.cpp
                                      app/realtime.cpp app/spectrum.cpp)
    target_include_directories(data2g_station PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(data2g_station PUBLIC data2g_core data2g_applog Qt6::Core Qt6::Network)
    target_compile_definitions(data2g_station PUBLIC QT_NO_KEYWORDS)  # the core has members named slots
    # RealtimeKit (real-time scheduling for the audio threads) is a D-Bus service: Linux, when Qt has DBus
    if(UNIX AND NOT APPLE AND NOT ANDROID)
      find_package(Qt6 6.4 COMPONENTS DBus QUIET)
      if(Qt6DBus_FOUND)
        target_link_libraries(data2g_station PUBLIC Qt6::DBus)
        target_compile_definitions(data2g_station PUBLIC DATA2G_HAVE_QTDBUS)
        message(STATUS "RealtimeKit (Qt DBus) for real-time audio threads")
      else()
        message(STATUS "Qt6 DBus not found: real-time audio threads only by direct permission, not RealtimeKit")
      endif()
    endif()
    # TCI (app/tci.*): the radio's audio, PTT and dial over a WebSocket, in place of a sound card and Hamlib
    find_package(Qt6 6.4 COMPONENTS WebSockets QUIET)
    if(Qt6WebSockets_FOUND)
      target_sources(data2g_station PRIVATE app/tci.cpp)
      target_link_libraries(data2g_station PUBLIC Qt6::WebSockets)
      target_compile_definitions(data2g_station PUBLIC DATA2G_HAVE_TCI)
      message(STATUS "TCI (Qt WebSockets)")
    else()
      message(STATUS "Qt6 WebSockets not found: no --tci")
    endif()
    if(TARGET data2g_audio)
      target_link_libraries(data2g_station PUBLIC data2g_audio)
      target_compile_definitions(data2g_station PUBLIC DATA2G_HAVE_AUDIO)
    endif()
    if(TARGET data2g_rig)
      target_link_libraries(data2g_station PUBLIC data2g_rig)
      target_compile_definitions(data2g_station PUBLIC DATA2G_HAVE_RIG)
    endif()
  endif()
endif()

# Every executable linking libhamlib: findable at run time. Windows has no
# rpath, so the DLLs are copied beside it (test_gui in tests/ too: without
# them it died in the loader, which ctest showed as a silent 120 s hang).
function(data2g_rig_rpath target)
  if(TARGET data2g_rig AND DATA2G_HAMLIB_RUNTIME_DIR)
    set_property(TARGET ${target} APPEND PROPERTY BUILD_RPATH "${DATA2G_HAMLIB_RUNTIME_DIR}")
    if(COMMAND data2g_hamlib_copy_runtime)  # not defined for a system Hamlib
      data2g_hamlib_copy_runtime(${target})
    endif()
  endif()
endfunction()

if(NOT DATA2G_BUILD_HOST STREQUAL "OFF")
  if(TARGET data2g_station)
    add_executable(data2g-host apps/data2g_host.cpp)
    target_link_libraries(data2g-host PRIVATE data2g_station)
    data2g_rig_rpath(data2g-host)
  elseif(DATA2G_BUILD_HOST STREQUAL "ON")
    message(FATAL_ERROR "DATA2G_BUILD_HOST=ON but Qt6 Network was not found")
  else()
    message(STATUS "Qt6 Network not found; building without data2g-host")
  endif()
endif()

# data2g-web: the station headless, with the GUI's windows as a web page
# (web/): Qt Core, Network and WebSockets (the Monitor tab's live feed; TCI's
# too). Built with data2g-host.
if(NOT DATA2G_BUILD_HOST STREQUAL "OFF" AND TARGET data2g_station AND NOT Qt6WebSockets_FOUND)
  message(STATUS "Qt6 WebSockets not found; building without data2g-web")
elseif(NOT DATA2G_BUILD_HOST STREQUAL "OFF" AND TARGET data2g_station)
  add_library(data2g_web STATIC web/web_ui.cpp)
  # qt_add_resources on the target: kept by the linker, though a static library's
  qt_add_resources(data2g_web web_page PREFIX /web BASE web FILES web/index.html web/login.html web/setup.html)
  target_include_directories(data2g_web PUBLIC web)
  target_link_libraries(data2g_web PUBLIC data2g_station Qt6::WebSockets)
  add_executable(data2g-web web/main.cpp)
  target_link_libraries(data2g-web PRIVATE data2g_web)
  data2g_rig_rpath(data2g-web)
endif()

# data2g-gui: a status window and a settings dialog over the same station.
# Qt Widgets only here (tools/check_layering.py); sound cards required.
if(NOT DATA2G_BUILD_GUI STREQUAL "OFF")
  set(_gui_missing "")
  find_package(Qt6 6.4 COMPONENTS Gui Widgets QUIET)
  if(NOT Qt6Widgets_FOUND)
    list(APPEND _gui_missing "Qt6 Widgets")
  endif()
  if(NOT TARGET data2g_station)
    list(APPEND _gui_missing "Qt6 Network")
  endif()
  if(NOT TARGET data2g_audio)
    list(APPEND _gui_missing "sound card audio (Qt6 Core for miniaudio, or Qt6 Multimedia with -DDATA2G_AUDIO_BACKEND=qt)")
  endif()
  string(REPLACE ";" ", " _gui_missing_text "${_gui_missing}")
  if(NOT _gui_missing)
    add_library(data2g_gui STATIC gui/main_window.cpp gui/settings_dialog.cpp gui/waterfall.cpp gui/constellation.cpp)
    set_target_properties(data2g_gui PROPERTIES AUTOMOC ON)
    target_include_directories(data2g_gui PUBLIC gui)
    target_link_libraries(data2g_gui PUBLIC data2g_station Qt6::Gui Qt6::Widgets)
    add_executable(data2g-gui gui/main.cpp packaging/icons.qrc)
    set_target_properties(data2g-gui PROPERTIES AUTORCC ON)
    target_link_libraries(data2g-gui PRIVATE data2g_gui)
    data2g_rig_rpath(data2g-gui)
    message(STATUS "data2g-gui: Qt ${Qt6_VERSION}")
  elseif(DATA2G_BUILD_GUI STREQUAL "ON")
    message(FATAL_ERROR "DATA2G_BUILD_GUI=ON but data2g-gui needs: ${_gui_missing_text}. "
                        "Install what is missing, or pass -DDATA2G_BUILD_GUI=OFF.")
  else()
    message(STATUS "Not building data2g-gui; missing: ${_gui_missing_text}")
  endif()
endif()

if(DATA2G_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

if(DATA2G_BUILD_PYMODULE)
  add_subdirectory(bindings)
endif()

# --- packaging: icon, version block, bundle (tools/package_app.sh) -------------
# Last, so it sees the apps however they were added. The GUI target is
# expected to be called data2g-gui.
set(DATA2G_PACKAGING_DIR "${CMAKE_CURRENT_SOURCE_DIR}/packaging")
# Another profile's user-facing programs carry its name (data2g-host-fm, data2g-gui-fm,
# data2g-web-fm), so one package can hold both profiles' (tools/package_app.sh).
if(DATA2G_PROFILE STREQUAL "hf")
  set(DATA2G_EXE_SUFFIX "")
  set(DATA2G_PRODUCT "Data2G")
  set(DATA2G_DESCRIPTION "Data2G HF data modem")
  set(DATA2G_BUNDLE_ID "org.cleverdomain.data2g")
else()
  set(DATA2G_EXE_SUFFIX "-${DATA2G_PROFILE}")
  string(TOUPPER "${DATA2G_PROFILE}" _profile_uc)
  set(DATA2G_PRODUCT "Data2G ${_profile_uc}")
  set(DATA2G_DESCRIPTION "Data2G ${_profile_uc} data modem")
  set(DATA2G_BUNDLE_ID "org.cleverdomain.data2g.${DATA2G_PROFILE}")
  foreach(app data2g-host data2g-gui data2g-web)
    if(TARGET ${app})
      set_target_properties(${app} PROPERTIES OUTPUT_NAME ${app}${DATA2G_EXE_SUFFIX})
    endif()
  endforeach()
endif()
foreach(app data2g-host data2g-gui data2g-web data2g-monitor)
  if(NOT TARGET ${app})
    continue()
  endif()
  if(WIN32)
    if(app STREQUAL "data2g-monitor")
      set(DATA2G_RC_NAME ${app})
    else()
      set(DATA2G_RC_NAME ${app}${DATA2G_EXE_SUFFIX})
    endif()
    configure_file(packaging/data2g.rc.in ${CMAKE_BINARY_DIR}/${app}.rc @ONLY)
    target_sources(${app} PRIVATE ${CMAKE_BINARY_DIR}/${app}.rc)
  endif()
endforeach()
if(TARGET data2g-gui AND APPLE)
  target_sources(data2g-gui PRIVATE ${DATA2G_PACKAGING_DIR}/data2g.icns)
  set_source_files_properties(${DATA2G_PACKAGING_DIR}/data2g.icns PROPERTIES MACOSX_PACKAGE_LOCATION Resources)
  set_target_properties(data2g-gui PROPERTIES
    MACOSX_BUNDLE ON
    MACOSX_BUNDLE_INFO_PLIST ${CMAKE_CURRENT_SOURCE_DIR}/cmake/MacOSXBundleInfo.plist.in
    MACOSX_BUNDLE_GUI_IDENTIFIER ${DATA2G_BUNDLE_ID}
    MACOSX_BUNDLE_BUNDLE_NAME "${DATA2G_PRODUCT}"
    MACOSX_BUNDLE_ICON_FILE data2g.icns
    MACOSX_BUNDLE_SHORT_VERSION_STRING ${PROJECT_VERSION}
    MACOSX_BUNDLE_BUNDLE_VERSION ${PROJECT_VERSION})
endif()
