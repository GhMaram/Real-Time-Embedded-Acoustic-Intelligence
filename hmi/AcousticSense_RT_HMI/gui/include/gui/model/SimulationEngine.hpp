#ifndef ACOUSTICSENSE_SIMULATION_ENGINE_HPP
#define ACOUSTICSENSE_SIMULATION_ENGINE_HPP
#include <array>
#include <cstdint>
#include <cstddef>
namespace acoustic {
enum class Precision { FP32, INT8 };
enum class State { Ready, Running, Completed, Stopped };
struct Config {
    Precision precision = Precision::INT8;
    unsigned loadPct = 25;
    unsigned deadlineMs = 100;
    unsigned samples = 50;
};
struct Sample {
    unsigned seq = 0;
    Precision precision = Precision::INT8;
    unsigned loadPct = 0;
    unsigned cpuPct = 0;
    float score = 0.0f;
    bool anomaly = false;
    unsigned inferUs = 0;
    unsigned responseUs = 0;
    unsigned deadlineUs = 0;
    bool miss = false;
};
class SimulationEngine {
public:
    enum { PeriodMs = 1000, HistoryCapacity = 60 };
    const Config& config() const { return config_; }
    State state() const { return state_; }
    unsigned processed() const { return processed_; }
    unsigned missed() const { return missed_; }
    unsigned progressPct() const { return processed_ * 100u / config_.samples; }
    bool hasSample() const { return processed_ != 0; }
    const Sample& latest() const { return latest_; }
    std::size_t historySize() const { return historySize_; }
    // Index zero is the oldest retained sample. False indicates invalid index.
    bool historyAt(std::size_t index, Sample& out) const {
        if (index >= historySize_) return false;
        out = history_[(historyHead_ + HistoryCapacity - historySize_ + index) % HistoryCapacity];
        return true;
    }
    bool configure(const Config& c) {
        if (state_ == State::Running || !valid(c)) return false;
        // Changing configuration invalidates old results to prevent a mixed run display.
        config_ = c;
        reset();
        return true;
    }
    bool start() {
        if (state_ == State::Running) return false;
        clearResults();
        state_ = State::Running;
        return true;
    }
    bool stop() {
        if (state_ != State::Running) return false;
        state_ = State::Stopped;
        carryMs_ = 0;
        return true;
    }
    void reset() { clearResults(); state_ = State::Ready; }
    // Call once per elapsed interval from the shared application model, not from individual screens.
    // Synthetic samples are emitted at one-second boundaries; return number newly produced.
    unsigned advance(unsigned elapsedMs) {
        if (state_ != State::Running) return 0;
        carryMs_ += elapsedMs;
        unsigned emitted = 0;
        while (carryMs_ >= PeriodMs && state_ == State::Running) {
            carryMs_ -= PeriodMs;
            generate();
            ++emitted;
        }
        if (state_ != State::Running) carryMs_ = 0;
        return emitted;
    }
    static bool valid(const Config& c) {
        return (c.precision == Precision::FP32 || c.precision == Precision::INT8)
            && (c.loadPct == 0 || c.loadPct == 25 || c.loadPct == 50 || c.loadPct == 75)
            && c.deadlineMs >= 10 && c.deadlineMs <= 1000 && c.deadlineMs % 10 == 0
            && c.samples >= 10 && c.samples <= 500 && c.samples % 10 == 0;
    }
private:
    void clearResults() {
        processed_ = missed_ = 0;
        carryMs_ = 0;
        historyHead_ = historySize_ = 0;
        latest_ = Sample();
    }
    void generate() {
        Sample s;
        s.seq = processed_ + 1;
        s.precision = config_.precision;
        s.loadPct = config_.loadPct;
        // All values below are deterministic mock data, not AI predictions or measured timing.
        const unsigned jitter = (s.seq * 137u + 23u) % 900u;
        s.anomaly = s.seq % 11u == 0 || (s.seq % 11u == 1u && s.seq > 1u);
        s.score = s.anomaly ? 0.70f + float(jitter % 250u) / 1000.0f
                           : 0.03f + float(jitter % 220u) / 1000.0f;
        s.inferUs = (config_.precision == Precision::INT8 ? 7000u : 11000u)
                   + config_.loadPct * 32u + jitter + (s.seq % 13u == 0 ? 4500u : 0u);
        s.responseUs = s.inferUs + 200u + config_.loadPct * 30u + jitter / 2u;
        s.cpuPct = config_.loadPct + 3u + jitter % 4u;
        s.deadlineUs = config_.deadlineMs * 1000u;
        s.miss = s.responseUs > s.deadlineUs;
        latest_ = s;
        history_[historyHead_] = s;
        historyHead_ = (historyHead_ + 1) % HistoryCapacity;
        if (historySize_ < HistoryCapacity) ++historySize_;
        ++processed_;
        if (s.miss) ++missed_;
        if (processed_ == config_.samples) state_ = State::Completed;
    }
    Config config_;
    State state_ = State::Ready;
    unsigned processed_ = 0, missed_ = 0;
    std::uint64_t carryMs_ = 0;
    Sample latest_;
    std::array<Sample, HistoryCapacity> history_{};
    std::size_t historyHead_ = 0, historySize_ = 0;
};
} // namespace acoustic
#endif
