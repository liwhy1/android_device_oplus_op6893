/*
 * SPDX-FileCopyrightText: 2026 The LineageOS Project
 * SPDX-License-Identifier: Apache-2.0
 */

/*
 * Ambient light leakage compensation.
 *
 *     leak = leak_lux * (backlight / brightness_max) ^ gamma
 *
 * Everything is runtime tunable, because it has to be calibrated per unit:
 *   persist.vendor.als_shim.leak_lux       lux reported at max backlight with
 *                                          a dark room and a white screen
 *   persist.vendor.als_shim.gamma          curve of the leak vs backlight
 *   persist.vendor.als_shim.brightness_max panel backlight maximum (10239)
 *   persist.vendor.als_shim.log            log every light value with its
 *                                          compensation, plus the open/activate/
 *                                          setDelay/batch calls, the wrapped
 *                                          sensor list and a per-window count
 *                                          of every event type that reaches
 *                                          poll()
 *
 *   persist.vendor.als_shim.clamp          enable the rear-ALS ceiling
 *   persist.vendor.als_shim.clamp_gain     multiplier applied to the rear lux
 *   persist.vendor.als_shim.clamp_offset   lux added to the rear estimate
 *   persist.vendor.als_shim.lift_gain      reported lux per rear lux above
 *                                          the dead zone (0 disables)
 *   persist.vendor.als_shim.tolerance      relative change kept from reaching
 *                                          the framework (0.1 = 10%)
 *
 */

#define LOG_TAG "sensors.als_shim"

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <string>
#include <unistd.h>

#include <android-base/properties.h>
#include <hardware/hardware.h>
#include <hardware/sensors.h>
#include <log/log.h>

namespace {

#if defined(__LP64__)
constexpr const char* kRealHalPath = "/vendor/lib64/hw/sensors.mt6893.so";
#else
constexpr const char* kRealHalPath = "/vendor/lib/hw/sensors.mt6893.so";
#endif

constexpr const char* kBacklightPath = "/sys/class/leds/lcd-backlight/brightness";

constexpr float kDefaultLeakLux = 0.0f;
constexpr float kDefaultGamma = 2.0f;
/* <disp_leds> backlight max-brightness on mt6893. */
constexpr float kDefaultBrightnessMax = 10239.0f;

/* Rear-ALS ceiling: reported_lux is capped at gain * rear_als + offset. The
 * rear mn29005 is the only content-independent reference on this device; the
 * front tcs3701 sits under the display and reads the OLED instead of the room
 * (measured 2026-12-07: 465 lux on a white image, 0 lux on a black one, same
 * backlight and same room). Gain and offset are plain line fits from
 * front-with-screen-off against rear at three light levels, and are meant to
 * be set by property on the device rather than rebuilt.
 *
 * The offset is a floor, not a fit term. The rear sensor reads 0 in a dim room
 * (measured 2026-12-12: 0 / 1.47 alternating on a white screen at backlight
 * 78), and a ceiling of 0 put the screen on its floor next to a lit room. With
 * gain 1.0 and offset 2.0 a rear of 0 gives a 2 lux ceiling, which passes the
 * weak front readings of a dim room through and still caps the 465 lux the
 * front sensor reports on a white image in the dark. 2 lux is 29 nits on the
 * brightness curve, above the 10 nit floor, so the slider stays usable. */
constexpr float kDefaultClampGain = 1.0f;
constexpr float kDefaultClampOffset = 2.0f;

/* Backlight is re-read at most this often; poll() is called ~10x/second. */
constexpr int64_t kBrightnessCacheNs = 200000000LL;
constexpr int64_t kLogIntervalNs = 2000000000LL;

/* Occlusion hold. A reading above kOcclusionHighLux followed by one below
 * kOcclusionLowLux is treated as the sensor being covered rather than the room
 * getting dark: the hand and a switched-off light both fall that fast, but the
 * screen sitting at its floor while the user is still looking at it is far more
 * annoying than a few seconds of stale brightness. */
constexpr float kOcclusionHighLux = 20.0f;
constexpr float kOcclusionLowLux = 3.0f;
constexpr int64_t kOcclusionHoldNs = 5000000000LL;

/* Rear dropout window. The mn29005 reports on-change and quantises in 1.47 lux
 * steps, and it drops to 0 for single samples in a lit room (measured
 * 2026-12-12: 0 / 1.47 alternating on a white screen). The ceiling therefore
 * uses the highest rear value of the last second, so one 0 sample cannot pull
 * the screen down. */
constexpr int64_t kRearPeakWindowNs = 1000000000LL;

/* Rear-ALS lift. The ceiling can only lower a value, so it can never fix a lit
 * room where the under-display sensor under-reads (measured 2026-12-12: front
 * 11 lux, rear 4.43 lux in the same room; the framework then keeps the screen
 * at 297/10239 backlight). The lift raises the reported value to
 * lift_gain * (rear - dead), so the rear sensor sets how bright a lit room may
 * make the screen. A dead zone of one rear step (1.47 lux) keeps a dim room and
 * a dark-room white image (rear 0 to 1.47) from lifting at all. Off by default
 * (lift_gain 0) so an uncalibrated tree behaves exactly like the ceiling-only
 * shim. */
constexpr float kDefaultLiftGain = 0.0f;
constexpr float kLiftDeadLux = 1.5f;

/* Front median filter. The under-display tcs3701 sits behind the panel, so a
 * change of screen content moves it much faster than the room does (measured
 * 2026-12-07: 465 lux on a white image, 0 lux on a black one, same room and
 * same backlight). The median of the last kMedianWindow raw readings ignores a
 * single such jump, while a real room change holds for several samples and
 * still gets through. Five samples is about 0.8 s at the measured 6 Hz. */
constexpr int kMedianWindow = 5;

/* The wrapped HAL reports on change only, so a median over old samples could
 * hold a real step back until another event arrives - and if the reading stops
 * changing, that event never comes and the screen would stay wrong. A jump of
 * more than this ratio is therefore taken as the new truth at once and
 * restarts the window. Screen-content jumps are far larger and are handled by
 * the clamp, not by this filter. */
constexpr float kMedianMaxRatio = 2.0f;

/* Tolerance window. The framework keeps a hysteresis of its own, but it is
 * tuned for a sensor that sees the room; this one sees the display, so a 3%
 * wobble would still move the screen. A change smaller than tolerance times
 * the last value reported to the framework is therefore not forwarded. The
 * value is never held below 1 lux, so a reading next to 0 can always move. */
constexpr float kDefaultTolerance = 0.1f;

int64_t NowNs() {
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<int64_t>(ts.tv_sec) * 1000000000LL + ts.tv_nsec;
}

float GetFloatProperty(const char* key, float def) {
    const std::string value = android::base::GetProperty(key, "");
    if (value.empty()) {
        return def;
    }

    errno = 0;
    char* end = nullptr;
    const float parsed = strtof(value.c_str(), &end);
    if (errno != 0 || end == value.c_str() || !std::isfinite(parsed)) {
        ALOGW("Ignoring invalid %s=\"%s\"", key, value.c_str());
        return def;
    }

    return parsed;
}

/* Module-wide state: the dlopen'd blob and the tuning. */
struct Shim {
    void* handle = nullptr;
    const struct sensors_module_t* real_module = nullptr;

    float leak_lux = kDefaultLeakLux;
    float gamma = kDefaultGamma;
    float brightness_max = kDefaultBrightnessMax;
    bool log_only = false;
    /* Forces the rear ALS on even when the clamp is off, for diagnostics.
     * Separate from log_only because the multi-HAL never asked for that handle
     * and only tolerates it, plus its log lines, while testing. */
    bool diag_rear = false;
    /* Activation is deferred to the first poll(): the multi-HAL opens the
     * device before it asks for the sensor list, so the rear ALS handle is
     * still unknown at open time. */
    bool diag_started = false;
    bool loaded = false;

    /* Diagnostics. */
    bool light_seen = false;
    bool list_logged = false;
    int opens = 0;

    float brightness = 0.0f;
    int64_t brightness_ns = 0;
    int64_t log_ns = 0;

    /* Last rear ALS reading and when it arrived, so every front light event
     * can carry the ambient reference that was current at the time. The rear
     * sensor reports on-change only, so its own events are rare. */
    float rear_value = -1.0f;
    int64_t rear_ns = 0;
    /* Occlusion hold: a hand over the rear sensor reads 0, exactly like a dark
     * room, so an abrupt fall to the floor keeps the previous ambient until
     * the hold expires. held_pending is the value that will be accepted then. */
    int64_t hold_until_ns = 0;
    bool held_pending = false;
    float held_value = 0.0f;
    /* Highest rear value inside kRearPeakWindowNs. */
    float rear_peak = -1.0f;
    int64_t rear_peak_ns = 0;

    /* Front median filter over the raw readings, and the value most recently
     * handed to the framework, which the tolerance window is measured
     * against. */
    float front_window[kMedianWindow] = {};
    int front_count = 0;
    int front_next = 0;
    float reported = -1.0f;
    float tolerance = kDefaultTolerance;

    /* Bound the reported value by the rear ALS. Off by default: the front
     * sensor sits under the display, so it measures the OLED rather than the
     * room, and only the rear sensor is content independent. */
    bool clamp = false;
    float clamp_gain = kDefaultClampGain;
    float clamp_offset = kDefaultClampOffset;
    /* Slope of the rear-ALS lift, in reported lux per rear lux above
     * kLiftDeadLux. 0 disables it. */
    float lift_gain = kDefaultLiftGain;

    /* Handles whose sensor_t declares SENSOR_TYPE_LIGHT. The MTK blob reports
     * those events with a vendor-private type (0x10000 | handle, e.g. 0x1005b
     * for the tcs3701), so the event type alone cannot identify ambient
     * light; the sensor list can. */
    static constexpr int kMaxLightHandles = 4;
    int32_t light_handles[kMaxLightHandles] = {};
    int light_handle_count = 0;

    /* The mn29005 rear ALS. It faces away from the display, so unlike the
     * under-display tcs3701 it cannot see screen content, which makes it the
     * only usable ambient reference here. Activated when clamping or when the
     * diagnostics prop asks for it. */
    int32_t diag_handle = -1;
    float diag_value = -1.0f;

    /* Every (type, handle) pair the wrapped HAL delivered since load, with a
     * running count that the periodic summary drains. */
    struct SeenEvent {
        int32_t type;
        int32_t handle;
        int count;
    };
    static constexpr int kMaxSeenEvents = 24;
    SeenEvent seen[kMaxSeenEvents] = {};
    int seen_count = 0;

    bool Ensure();
    void LoadConfig();
    void RefreshBrightness();
    float CurrentLeakLux();
    float PushFront(float value);
};

/* Insert the reading into the front window and return its median. */
float Shim::PushFront(float value) {
    front_window[front_next] = value;
    front_next = (front_next + 1) % kMedianWindow;
    if (front_count < kMedianWindow) {
        front_count++;
    }

    float sorted[kMedianWindow];
    for (int i = 0; i < front_count; i++) {
        sorted[i] = front_window[i];
    }
    for (int i = 1; i < front_count; i++) {
        const float key = sorted[i];
        int j = i - 1;
        while (j >= 0 && sorted[j] > key) {
            sorted[j + 1] = sorted[j];
            j--;
        }
        sorted[j + 1] = key;
    }

    const float median = sorted[front_count / 2];
    if (value > median * kMedianMaxRatio || value * kMedianMaxRatio < median) {
        for (int i = 0; i < kMedianWindow; i++) {
            front_window[i] = value;
        }
        front_count = kMedianWindow;
        front_next = 0;
        return value;
    }

    return median;
}

/* Per-open state. `wrapper` must stay first: the framework hands us back a
 * pointer to it, and the device is derived from that pointer. The real device
 * is deliberately not shared between opens - doing that made a second open
 * redirect every earlier wrapper to the newest vendor device. */
struct ShimDevice {
    struct sensors_poll_device_1 wrapper;
    struct sensors_poll_device_1* real = nullptr;
};

Shim gShim;

/* True for any event that carries an ambient light reading. */
bool IsLightEvent(const sensors_event_t& event) {
    if (event.type == SENSOR_TYPE_LIGHT) {
        return true;
    }

    for (int i = 0; i < gShim.light_handle_count; i++) {
        if (gShim.light_handles[i] == event.sensor) {
            return true;
        }
    }

    return false;
}

ShimDevice* ToDevice(struct hw_device_t* device) {
    return reinterpret_cast<ShimDevice*>(device);
}

bool Shim::Ensure() {
    if (loaded) {
        return true;
    }

    handle = dlopen(kRealHalPath, RTLD_NOW | RTLD_LOCAL);
    if (handle == nullptr) {
        ALOGE("Unable to load %s: %s", kRealHalPath, dlerror());
        return false;
    }

    /* HAL_MODULE_INFO_SYM is `HMI` (libhardware aliases the symbol), which is
     * what sensors.mt6893.so exports even though it is not a separate entry in
     * its dynsym list as "HAL_MODULE_INFO_SYM". */
    auto* module = static_cast<const struct sensors_module_t*>(
            dlsym(handle, HAL_MODULE_INFO_SYM_AS_STR));
    if (module == nullptr) {
        ALOGE("%s does not export %s", kRealHalPath, HAL_MODULE_INFO_SYM_AS_STR);
        dlclose(handle);
        handle = nullptr;
        return false;
    }

    real_module = module;
    LoadConfig();
    loaded = true;

    ALOGI("Loaded %s, leak_lux=%g gamma=%g brightness_max=%g log=%d", kRealHalPath, leak_lux,
          gamma, brightness_max, log_only);
    return true;
}

void Shim::LoadConfig() {
    leak_lux = GetFloatProperty("persist.vendor.als_shim.leak_lux", kDefaultLeakLux);
    gamma = GetFloatProperty("persist.vendor.als_shim.gamma", kDefaultGamma);
    brightness_max = GetFloatProperty("persist.vendor.als_shim.brightness_max",
                                      kDefaultBrightnessMax);
    log_only = android::base::GetBoolProperty("persist.vendor.als_shim.log", false);
    diag_rear = android::base::GetBoolProperty("persist.vendor.als_shim.rear_als", false);
    clamp = android::base::GetBoolProperty("persist.vendor.als_shim.clamp", false);
    clamp_gain = GetFloatProperty("persist.vendor.als_shim.clamp_gain", kDefaultClampGain);
    clamp_offset = GetFloatProperty("persist.vendor.als_shim.clamp_offset", kDefaultClampOffset);
    lift_gain = GetFloatProperty("persist.vendor.als_shim.lift_gain", kDefaultLiftGain);
    tolerance = GetFloatProperty("persist.vendor.als_shim.tolerance", kDefaultTolerance);

    if (tolerance < 0.0f || !std::isfinite(tolerance)) {
        tolerance = kDefaultTolerance;
    }

    if (gamma <= 0.0f) {
        gamma = 1.0f;
    }
    if (brightness_max <= 0.0f) {
        brightness_max = kDefaultBrightnessMax;
    }
}

void Shim::RefreshBrightness() {
    const int64_t now = NowNs();
    if (now - brightness_ns < kBrightnessCacheNs) {
        return;
    }
    brightness_ns = now;

    int fd = open(kBacklightPath, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        brightness = 0.0f;
        return;
    }

    char buf[32] = {};
    const ssize_t len = read(fd, buf, sizeof(buf) - 1);
    close(fd);

    brightness = (len > 0) ? strtof(buf, nullptr) : 0.0f;
    if (brightness < 0.0f) {
        brightness = 0.0f;
    }
}

float Shim::CurrentLeakLux() {
    if (leak_lux <= 0.0f) {
        return 0.0f;
    }

    RefreshBrightness();
    if (brightness <= 0.0f) {
        return 0.0f;
    }

    float ratio = brightness / brightness_max;
    if (ratio > 1.0f) {
        ratio = 1.0f;
    }

    return leak_lux * powf(ratio, gamma);
}

int ShimClose(struct hw_device_t* device) {
    auto* dev = ToDevice(device);
    struct sensors_poll_device_1* real = dev->real;
    dev->real = nullptr;

    int err = 0;
    if (real != nullptr) {
        auto* real_v0 = reinterpret_cast<struct sensors_poll_device_t*>(real);
        err = real_v0->common.close(&real_v0->common);
    }

    delete dev;
    return err;
}

int ShimActivate(struct sensors_poll_device_t* device, int handle, int enabled) {
    auto* dev = ToDevice(reinterpret_cast<struct hw_device_t*>(device));
    if (dev->real == nullptr) {
        return -ENODEV;
    }

    auto* real = reinterpret_cast<struct sensors_poll_device_t*>(dev->real);
    const int err = real->activate(real, handle, enabled);

    if (gShim.log_only) {
        ALOGI("activate handle=0x%x enabled=%d -> %d", handle, enabled, err);
    }

    return err;
}

int ShimSetDelay(struct sensors_poll_device_t* device, int handle, int64_t sampling_period_ns) {
    auto* dev = ToDevice(reinterpret_cast<struct hw_device_t*>(device));
    if (dev->real == nullptr) {
        return -ENODEV;
    }

    if (gShim.log_only) {
        ALOGI("setDelay handle=0x%x period=%" PRId64, handle, sampling_period_ns);
    }

    auto* real = reinterpret_cast<struct sensors_poll_device_t*>(dev->real);
    return real->setDelay(real, handle, sampling_period_ns);
}

int ShimPoll(struct sensors_poll_device_t* device, sensors_event_t* data, int count) {
    auto* dev = ToDevice(reinterpret_cast<struct hw_device_t*>(device));
    if (dev->real == nullptr) {
        return -ENODEV;
    }

    auto* real = reinterpret_cast<struct sensors_poll_device_t*>(dev->real);

    /* The framework never requests the rear ALS, so the shim turns it on
     * itself: it is the ambient reference the under-display sensor cannot
     * provide. Needed by the clamp, and by log mode for diagnostics. Deferred
     * to here because the multi-HAL opens the device before it asks for the
     * sensor list, so the handle is still unknown in ShimOpen. */
    if ((gShim.diag_rear || gShim.clamp) && !gShim.diag_started && gShim.diag_handle >= 0) {
        gShim.diag_started = true;
        const int delay_err = real->setDelay(real, gShim.diag_handle, 200000000LL);
        const int act_err = real->activate(real, gShim.diag_handle, 1);
        ALOGI("diag rear_als activate handle=0x%x -> %d (delay -> %d)", gShim.diag_handle,
              act_err, delay_err);
    }

    const int n = real->poll(real, data, count);
    if (n <= 0) {
        return n;
    }

    /* CurrentLeakLux() bails out early when compensation is off, so make sure
     * the backlight value is fresh for the first-event and logging paths. */
    if (gShim.log_only || !gShim.light_seen) {
        gShim.RefreshBrightness();
    }

    const float leak = gShim.CurrentLeakLux();
    /* Bail out at the earliest point where nothing below could change the data.
     * The rear handling and the clamp below still matter with the leak model
     * switched off, so they have to keep this fast path disabled. */
    if (leak <= 0.0f && !gShim.log_only && !gShim.diag_rear && !gShim.clamp &&
        gShim.light_seen) {
        return n;
    }

    const int64_t now = NowNs();
    const bool log = gShim.log_only && (now - gShim.log_ns >= kLogIntervalNs);

    /* The sensor reports on-change, so an expired hold has to be committed
     * here rather than waiting for another event that may never come. */
    if (gShim.hold_until_ns != 0 && now >= gShim.hold_until_ns) {
        if (gShim.held_pending) {
            gShim.rear_value = gShim.held_value;
            gShim.rear_ns = gShim.hold_until_ns;
        }
        gShim.hold_until_ns = 0;
        gShim.held_pending = false;
        if (gShim.log_only) {
            ALOGI("rear_als: occlusion hold expired, ambient=%g",
                  static_cast<double>(gShim.rear_value));
        }
    }
    int lights = 0;

    for (int i = 0; i < n; i++) {
        if (gShim.log_only) {
            int seen = -1;
            for (int j = 0; j < gShim.seen_count; j++) {
                if (gShim.seen[j].type == data[i].type &&
                    gShim.seen[j].handle == data[i].sensor) {
                    seen = j;
                    break;
                }
            }
            if (seen < 0 && gShim.seen_count < Shim::kMaxSeenEvents) {
                seen = gShim.seen_count++;
                gShim.seen[seen].type = data[i].type;
                gShim.seen[seen].handle = data[i].sensor;
                gShim.seen[seen].count = 0;
                ALOGI("new event type=%d handle=0x%x data=%g,%g,%g,%g", data[i].type,
                      data[i].sensor, static_cast<double>(data[i].data[0]),
                      static_cast<double>(data[i].data[1]),
                      static_cast<double>(data[i].data[2]),
                      static_cast<double>(data[i].data[3]));
            }
            if (seen >= 0) {
                gShim.seen[seen].count++;
            }
        }

        /* The rear ALS is never altered, only cached: it is the ambient
         * reference the front sensor cannot provide, and it is shown next to
         * the front reading so the two can be compared. */
        if ((gShim.diag_rear || gShim.clamp) && gShim.diag_handle >= 0 &&
            data[i].sensor == gShim.diag_handle) {
            const float value = data[i].data[0];
            if (value < kOcclusionLowLux && gShim.hold_until_ns != 0 &&
                now < gShim.hold_until_ns) {
                /* Still inside the hold: remember what the sensor wants and
                 * keep reporting the ambient from before it was covered. A
                 * recovery is accepted at once by the branch below. */
                gShim.held_pending = true;
                gShim.held_value = value;
            } else if (value < kOcclusionLowLux && gShim.rear_value >= kOcclusionHighLux) {
                gShim.hold_until_ns = now + kOcclusionHoldNs;
                gShim.held_pending = true;
                gShim.held_value = value;
                if (gShim.log_only) {
                    ALOGI("rear_als: occlusion hold from %g, ignoring %g",
                          static_cast<double>(gShim.rear_value), static_cast<double>(value));
                }
            } else {
                gShim.rear_value = value;
                gShim.rear_ns = now;
                gShim.hold_until_ns = 0;
                gShim.held_pending = false;
                if (gShim.rear_peak_ns == 0 ||
                    now - gShim.rear_peak_ns > kRearPeakWindowNs) {
                    gShim.rear_peak = value;
                } else if (value > gShim.rear_peak) {
                    gShim.rear_peak = value;
                }
                gShim.rear_peak_ns = now;
            }
            if (log && data[i].data[0] != gShim.diag_value) {
                gShim.diag_value = data[i].data[0];
                ALOGI("rear_als: type=%d raw=%g", data[i].type,
                      static_cast<double>(data[i].data[0]));
            }
        }

        if (!IsLightEvent(data[i])) {
            continue;
        }
        lights++;

        const float raw = data[i].data[0];
        const float median = gShim.PushFront(raw);
        float compensated = (median > leak) ? median - leak : 0.0f;

        /* The under-display sensor cannot tell a white image from daylight, so
         * cap what it reports at what the rear ALS says the room is worth.
         * Only ever lowers the value, never raises it. */
        bool clamped = false;
        bool lifted = false;
        float lift = 0.0f;
        float reference = gShim.rear_value;
        if (gShim.rear_peak > reference &&
            now - gShim.rear_peak_ns <= kRearPeakWindowNs) {
            reference = gShim.rear_peak;
        }
        const float ceiling = gShim.clamp_gain * reference + gShim.clamp_offset;
        if (gShim.clamp && reference >= 0.0f && compensated > ceiling) {
            compensated = (ceiling > 0.0f) ? ceiling : 0.0f;
            clamped = true;
        }

        /* Rear-ALS lift: the ceiling above only lowers, so a lit room the front
         * sensor under-reads stays dark. Lift from the uncorrected rear value,
         * not the peak: one brief bright sample should not hold a bright screen
         * for a second. */
        if (gShim.clamp && gShim.lift_gain > 0.0f && gShim.rear_value > kLiftDeadLux) {
            lift = gShim.lift_gain * (gShim.rear_value - kLiftDeadLux);
            if (lift > compensated) {
                compensated = lift;
                lifted = true;
                clamped = false;
            }
        }

        /* Tolerance window: hold the last reported value while the new one
         * sits inside it, so panel noise does not move the screen. */
        bool held = false;
        if (gShim.reported >= 0.0f && gShim.tolerance > 0.0f) {
            const float base = (gShim.reported > 1.0f) ? gShim.reported : 1.0f;
            if (fabsf(compensated - gShim.reported) <= gShim.tolerance * base) {
                compensated = gShim.reported;
                held = true;
            }
        }
        if (!held) {
            gShim.reported = compensated;
        }

        if (!gShim.light_seen) {
            gShim.light_seen = true;
            ALOGI("first light event: type=%d handle=0x%x raw=%g (backlight=%g)", data[i].type,
                  data[i].sensor, static_cast<double>(raw), static_cast<double>(gShim.brightness));
        }

        /* Every light event is logged in diagnostic mode: the sensor is
         * on-change, so these are rare and a throttled log would hide them. */
        if (gShim.log_only) {
            const char* marker = held      ? " [held]"
                                 : lifted  ? " [lifted]"
                                 : clamped ? " [clamped]"
                                           : "";
            if (gShim.rear_value >= 0.0f) {
                ALOGI("light: raw=%g median=%g leak=%g compensated=%g%s (backlight=%g) "
                      "rear=%g@%.1fs ceiling=%g lift=%g",
                      static_cast<double>(raw), static_cast<double>(median),
                      static_cast<double>(leak), static_cast<double>(compensated), marker,
                      static_cast<double>(gShim.brightness),
                      static_cast<double>(gShim.rear_value),
                      (now - gShim.rear_ns) / 1e9, static_cast<double>(ceiling),
                      static_cast<double>(lift));
            } else {
                ALOGI("light: raw=%g median=%g leak=%g compensated=%g%s (backlight=%g)",
                      static_cast<double>(raw), static_cast<double>(median),
                      static_cast<double>(leak), static_cast<double>(compensated), marker,
                      static_cast<double>(gShim.brightness));
            }
        }

        if (clamped || lifted || held || leak > 0.0f) {
            data[i].data[0] = compensated;
        }
    }

    /* The per-window histogram is what proves whether the light sensor shares
     * this poll path at all: it counts every event since the previous report,
     * not just the events of the single poll call that happens to log. */
    if (log) {
        char summary[384];
        int len = snprintf(summary, sizeof(summary), "poll window: light x%d,", lights);
        for (int j = 0; j < gShim.seen_count && len > 0 &&
                        len < static_cast<int>(sizeof(summary)); j++) {
            auto& entry = gShim.seen[j];
            if (entry.count == 0) {
                continue;
            }
            len += snprintf(summary + len, sizeof(summary) - len, " type=%d h=0x%x x%d",
                            entry.type, entry.handle, entry.count);
            entry.count = 0;
        }
        ALOGI("%s", summary);
        gShim.log_ns = now;
    }

    return n;
}

int ShimBatch(struct sensors_poll_device_1* device, int handle, int flags,
              int64_t sampling_period_ns, int64_t max_report_latency_ns) {
    auto* dev = ToDevice(reinterpret_cast<struct hw_device_t*>(device));
    if (dev->real == nullptr || dev->real->batch == nullptr) {
        return -ENODEV;
    }

    if (gShim.log_only) {
        ALOGI("batch handle=0x%x flags=%d period=%" PRId64 " latency=%" PRId64, handle, flags,
              sampling_period_ns, max_report_latency_ns);
    }

    return dev->real->batch(dev->real, handle, flags, sampling_period_ns, max_report_latency_ns);
}

int ShimFlush(struct sensors_poll_device_1* device, int handle) {
    auto* dev = ToDevice(reinterpret_cast<struct hw_device_t*>(device));
    if (dev->real == nullptr || dev->real->flush == nullptr) {
        return -ENODEV;
    }

    return dev->real->flush(dev->real, handle);
}

int ShimGetSensorsList(struct sensors_module_t* module, struct sensor_t const** list) {
    (void)module;

    if (!gShim.Ensure()) {
        return -ENODEV;
    }

    const int n = gShim.real_module->get_sensors_list(
            const_cast<struct sensors_module_t*>(gShim.real_module), list);

    if (n > 0 && list != nullptr) {
        gShim.light_handle_count = 0;
        for (int i = 0; i < n && gShim.light_handle_count < Shim::kMaxLightHandles; i++) {
            if ((*list)[i].type != SENSOR_TYPE_LIGHT) {
                continue;
            }
            const int32_t handle = (*list)[i].handle;
            gShim.light_handles[gShim.light_handle_count++] = handle;
            ALOGI("light sensor handle=0x%x name=%s", handle,
                  (*list)[i].name != nullptr ? (*list)[i].name : "?");
        }

        for (int i = 0; i < n; i++) {
            const char* name = (*list)[i].name;
            if (name != nullptr && strstr(name, "rear_als") != nullptr) {
                gShim.diag_handle = (*list)[i].handle;
                ALOGI("diag rear ALS handle=0x%x type=%d name=%s", gShim.diag_handle,
                      (*list)[i].type, name);
                break;
            }
        }
    }

    if (gShim.log_only && n > 0 && list != nullptr && !gShim.list_logged) {
        gShim.list_logged = true;
        ALOGI("wrapped sensor list: %d entries", n);
        for (int i = 0; i < n; i++) {
            ALOGI("sensor handle=0x%x type=%d name=%s", (*list)[i].handle, (*list)[i].type,
                  (*list)[i].name != nullptr ? (*list)[i].name : "?");
        }
    }

    return n;
}

int ShimSetOperationMode(unsigned int mode) {
    if (!gShim.Ensure() || gShim.real_module->set_operation_mode == nullptr) {
        return 0;
    }

    return gShim.real_module->set_operation_mode(mode);
}

int ShimOpen(const struct hw_module_t* module, const char* id, struct hw_device_t** device) {
    (void)module;

    if (device == nullptr) {
        return -EINVAL;
    }
    if (!gShim.Ensure()) {
        return -ENODEV;
    }

    struct hw_device_t* real_device = nullptr;
    const int err =
            gShim.real_module->common.methods->open(&gShim.real_module->common, id, &real_device);
    if (err != 0) {
        ALOGE("Wrapped HAL failed to open: %d", err);
        return err;
    }
    if (real_device == nullptr) {
        return -ENODEV;
    }

    auto* dev = new ShimDevice();
    dev->real = reinterpret_cast<struct sensors_poll_device_1*>(real_device);

    memset(&dev->wrapper, 0, sizeof(dev->wrapper));
    memcpy(&dev->wrapper, dev->real, sizeof(struct sensors_poll_device_t));

    auto* wrapper = reinterpret_cast<struct sensors_poll_device_t*>(&dev->wrapper);
    wrapper->common.close = ShimClose;
    wrapper->activate = ShimActivate;
    wrapper->setDelay = ShimSetDelay;
    wrapper->poll = ShimPoll;

    dev->wrapper.batch = ShimBatch;
    dev->wrapper.flush = ShimFlush;

    *device = &wrapper->common;

        gShim.opens++;

    if (gShim.log_only) {
        ALOGI("open #%d (version 0x%x)", gShim.opens, wrapper->common.version);
    } else {
        ALOGD("Opened wrapped sensors HAL (version 0x%x)", wrapper->common.version);
    }
    return 0;
}

struct hw_module_methods_t gShimMethods = {
        ShimOpen,
};

}  // namespace

__attribute__((visibility("default"))) struct sensors_module_t HAL_MODULE_INFO_SYM = {
        {
                HARDWARE_MODULE_TAG,
                HARDWARE_MODULE_API_VERSION(1, 0),
                HARDWARE_HAL_API_VERSION,
                SENSORS_HARDWARE_MODULE_ID,
                "op6893 ambient light leakage shim",
                "The LineageOS Project",
                &gShimMethods,
                nullptr,
                {},
        },
        ShimGetSensorsList,
        ShimSetOperationMode,
};
