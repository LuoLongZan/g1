#pragma once

#include <cuda_runtime_api.h>
#include <pybind11/pybind11.h>

#include <initializer_list>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// CUDA-event timer used by the rasterizer.  The historical path is retained
// when fast_path is false.  The opt-in fast path leases events from a bounded
// pool and can defer elapsed-time queries until the end of the training batch.
class MyTimerOnGPU {
public:
    explicit MyTimerOnGPU(
        bool fast_path = false,
        bool record_all = true,
        std::initializer_list<const char*> required_names = {},
        bool enabled = true);
    ~MyTimerOnGPU();

    MyTimerOnGPU(const MyTimerOnGPU&) = delete;
    MyTimerOnGPU& operator=(const MyTimerOnGPU&) = delete;

    void start(const std::string& name);
    void stop(const std::string& name);

    double elapsedMilliseconds(
        const std::string& name,
        const std::string& mode = "average");

    // Wait for sync_through once, then query every requested interval.  The
    // caller must choose a stop event ordered after all requested stop events.
    double elapsedMillisecondsSum(
        const std::vector<std::string>& names,
        const std::string& sync_through);

    // Transfer the requested event pairs to the process pending queue.  A
    // later flush writes their summed CUDA elapsed time to stats_collector.
    void deferElapsedMillisecondsSum(
        const pybind11::dict& stats_collector,
        const std::string& field,
        const std::vector<std::string>& names);

    void printAllTimes(
        int iteration,
        int world_size,
        int local_rank,
        std::string log_folder,
        bool print_prefix);

private:
    bool shouldRecord(const std::string& name) const;
    double elapsedMillisecondsWithoutSync(const std::string& name);
    void releaseFastPathEvents();

    bool fast_path_;
    bool record_all_;
    bool enabled_;
    int device_;
    std::unordered_set<std::string> required_names_;
    std::unordered_map<std::string, double> durations_;
    std::unordered_map<std::string, cudaEvent_t> start_events_;
    std::unordered_map<std::string, cudaEvent_t> stop_events_;
    std::unordered_map<std::string, unsigned long long> stop_sequence_;
    unsigned long long next_stop_sequence_;
    std::string last_stop_name_;
};

// Resolves all deferred rasterizer timing records.  Fast-path rasterizer work
// is issued on CUDA's legacy default stream, so one newly-recorded tail event
// per device completes every earlier timing event on that device.
void FlushDeferredRasterizerTimers();

// Test/diagnostic hook: number of deferred per-field records not yet flushed.
std::size_t DeferredRasterizerTimerCount();
