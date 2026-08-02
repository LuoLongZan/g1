#include "timers.h"

#include <algorithm>
#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace py = pybind11;

namespace {

void checkCuda(cudaError_t status, const char* operation)
{
    if (status == cudaSuccess)
        return;
    throw std::runtime_error(
        std::string(operation) + " failed: " + cudaGetErrorString(status));
}

struct EventPool {
    std::mutex mutex;
    std::unordered_map<int, std::vector<cudaEvent_t>> free_events;

    cudaEvent_t acquire(int device)
    {
        std::lock_guard<std::mutex> guard(mutex);
        auto& events = free_events[device];
        if (!events.empty()) {
            cudaEvent_t event = events.back();
            events.pop_back();
            return event;
        }

        int previous_device = device;
        checkCuda(cudaGetDevice(&previous_device), "cudaGetDevice");
        if (previous_device != device)
            checkCuda(cudaSetDevice(device), "cudaSetDevice");
        cudaEvent_t event = nullptr;
        cudaError_t create_status = cudaEventCreate(&event);
        if (previous_device != device)
            (void)cudaSetDevice(previous_device);
        checkCuda(create_status, "cudaEventCreate");
        return event;
    }

    void release(int device, cudaEvent_t event)
    {
        if (event == nullptr)
            return;
        std::lock_guard<std::mutex> guard(mutex);
        free_events[device].push_back(event);
    }

    ~EventPool()
    {
        int previous_device = 0;
        const bool have_previous_device = cudaGetDevice(&previous_device) == cudaSuccess;
        for (auto& per_device : free_events) {
            if (cudaSetDevice(per_device.first) != cudaSuccess)
                continue;
            for (cudaEvent_t event : per_device.second)
                (void)cudaEventDestroy(event);
        }
        if (have_previous_device)
            (void)cudaSetDevice(previous_device);
    }
};

EventPool& eventPool()
{
    // Intentionally process-lifetime.  Destruction releases the bounded cache;
    // CUDA teardown errors are ignored in EventPool::~EventPool().
    static EventPool pool;
    return pool;
}

struct PendingPair {
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
};

struct PendingStat {
    int device = 0;
    py::dict stats_collector;
    std::string field;
    std::vector<PendingPair> pairs;
};

struct PendingState {
    std::mutex mutex;
    std::vector<PendingStat> stats;
};

PendingState& pendingState()
{
    // This object intentionally has no destructor that touches Python.  The
    // training loop flushes every enabled batch while the GIL is held.
    static PendingState* state = new PendingState();
    return *state;
}

} // namespace

MyTimerOnGPU::MyTimerOnGPU(
    bool fast_path,
    bool record_all,
    std::initializer_list<const char*> required_names,
    bool enabled)
    : fast_path_(fast_path),
      record_all_(record_all),
      enabled_(enabled),
      device_(0),
      next_stop_sequence_(0)
{
    if (enabled_)
        (void)cudaGetDevice(&device_);
    for (const char* name : required_names)
        required_names_.emplace(name);
}

MyTimerOnGPU::~MyTimerOnGPU()
{
    // The false branch deliberately preserves the historical implementation,
    // including its event lifetime, so the default-off A/B baseline is not
    // silently paced differently.  The production fast path is bounded.
    if (fast_path_)
        releaseFastPathEvents();
}

bool MyTimerOnGPU::shouldRecord(const std::string& name) const
{
    return enabled_ &&
        (!fast_path_ || record_all_ || required_names_.count(name) != 0);
}

void MyTimerOnGPU::start(const std::string& name)
{
    if (!shouldRecord(name))
        return;

    cudaEvent_t event = nullptr;
    if (fast_path_)
        event = eventPool().acquire(device_);
    else
        (void)cudaEventCreate(&event);
    checkCuda(cudaEventRecord(event), "cudaEventRecord(start)");
    start_events_[name] = event;
    durations_[name] = -1.0;
}

void MyTimerOnGPU::stop(const std::string& name)
{
    if (!shouldRecord(name))
        return;

    cudaEvent_t event = nullptr;
    if (fast_path_)
        event = eventPool().acquire(device_);
    else
        (void)cudaEventCreate(&event);
    checkCuda(cudaEventRecord(event), "cudaEventRecord(stop)");
    stop_events_[name] = event;
    stop_sequence_[name] = next_stop_sequence_++;
    last_stop_name_ = name;
}

double MyTimerOnGPU::elapsedMillisecondsWithoutSync(const std::string& name)
{
    auto duration = durations_.find(name);
    if (duration != durations_.end() && duration->second > -0.5)
        return duration->second;

    float milliseconds = 0.0f;
    checkCuda(
        cudaEventElapsedTime(
            &milliseconds, start_events_.at(name), stop_events_.at(name)),
        "cudaEventElapsedTime");
    durations_[name] = static_cast<double>(milliseconds);
    return static_cast<double>(milliseconds);
}

double MyTimerOnGPU::elapsedMilliseconds(
    const std::string& name,
    const std::string& mode)
{
    (void)mode;
    auto duration = durations_.find(name);
    if (duration != durations_.end() && duration->second > -0.5)
        return duration->second;
    checkCuda(cudaEventSynchronize(stop_events_.at(name)), "cudaEventSynchronize");
    return elapsedMillisecondsWithoutSync(name);
}

double MyTimerOnGPU::elapsedMillisecondsSum(
    const std::vector<std::string>& names,
    const std::string& sync_through)
{
    const auto sync_sequence = stop_sequence_.at(sync_through);
    for (const std::string& name : names) {
        if (stop_sequence_.at(name) > sync_sequence) {
            throw std::runtime_error(
                "elapsedMillisecondsSum sync event precedes requested interval: " + name);
        }
    }

    checkCuda(
        cudaEventSynchronize(stop_events_.at(sync_through)),
        "cudaEventSynchronize(batch)");
    double total = 0.0;
    for (const std::string& name : names)
        total += elapsedMillisecondsWithoutSync(name);
    return total;
}

void MyTimerOnGPU::deferElapsedMillisecondsSum(
    const py::dict& stats_collector,
    const std::string& field,
    const std::vector<std::string>& names)
{
    if (!fast_path_)
        throw std::runtime_error("deferred rasterizer timers require fast_path");

    PendingStat pending;
    pending.device = device_;
    pending.stats_collector = stats_collector;
    pending.field = field;
    pending.pairs.reserve(names.size());

    for (const std::string& name : names) {
        auto start = start_events_.find(name);
        auto stop = stop_events_.find(name);
        if (start == start_events_.end() || stop == stop_events_.end())
            throw std::runtime_error("missing deferred rasterizer timer interval: " + name);
        pending.pairs.push_back({start->second, stop->second});
        start_events_.erase(start);
        stop_events_.erase(stop);
        durations_.erase(name);
        stop_sequence_.erase(name);
    }

    std::lock_guard<std::mutex> guard(pendingState().mutex);
    pendingState().stats.push_back(std::move(pending));
}

void MyTimerOnGPU::releaseFastPathEvents()
{
    for (const auto& item : start_events_)
        eventPool().release(device_, item.second);
    for (const auto& item : stop_events_)
        eventPool().release(device_, item.second);
    start_events_.clear();
    stop_events_.clear();
}

void MyTimerOnGPU::printAllTimes(
    int iteration,
    int world_size,
    int local_rank,
    std::string log_folder,
    bool print_prefix)
{
    char prefix[64];
    std::snprintf(
        prefix, sizeof(prefix), "\nit=%d,ws:%d,rk=%d  -->\n",
        iteration, world_size, local_rank);
    std::string filename =
        log_folder + "/gpu_time_ws=" + std::to_string(world_size) +
        "_rk=" + std::to_string(local_rank) + ".log";

    std::vector<std::pair<std::string, double>> sorted_times(
        durations_.begin(), durations_.end());
    std::sort(
        sorted_times.begin(), sorted_times.end(),
        [](const auto& a, const auto& b) { return a.first < b.first; });

    if (fast_path_ && !last_stop_name_.empty()) {
        checkCuda(
            cudaEventSynchronize(stop_events_.at(last_stop_name_)),
            "cudaEventSynchronize(printAllTimes)");
    }

    FILE* fp = std::fopen(filename.c_str(), "a");
    if (fp == nullptr)
        throw std::runtime_error("failed to open rasterizer timer log: " + filename);
    if (print_prefix)
        std::fprintf(fp, "%s", prefix);
    for (const auto& item : sorted_times) {
        const double milliseconds = fast_path_
            ? elapsedMillisecondsWithoutSync(item.first)
            : elapsedMilliseconds(item.first, "sum");
        std::fprintf(fp, "%s time: %f ms\n", item.first.c_str(), milliseconds);
    }
    std::fclose(fp);
}

void FlushDeferredRasterizerTimers()
{
    std::vector<PendingStat> pending;
    {
        std::lock_guard<std::mutex> guard(pendingState().mutex);
        pending.swap(pendingState().stats);
    }
    if (pending.empty())
        return;

    int previous_device = 0;
    checkCuda(cudaGetDevice(&previous_device), "cudaGetDevice(flush)");
    int current_device = previous_device;

    std::unordered_set<int> devices;
    for (const PendingStat& stat : pending)
        devices.insert(stat.device);

    for (int device : devices) {
        if (device != current_device) {
            checkCuda(cudaSetDevice(device), "cudaSetDevice(flush)");
            current_device = device;
        }
        cudaEvent_t tail = eventPool().acquire(device);
        checkCuda(cudaEventRecord(tail), "cudaEventRecord(flush tail)");
        checkCuda(cudaEventSynchronize(tail), "cudaEventSynchronize(flush tail)");
        eventPool().release(device, tail);
    }

    for (PendingStat& stat : pending) {
        if (stat.device != current_device) {
            checkCuda(cudaSetDevice(stat.device), "cudaSetDevice(resolve)");
            current_device = stat.device;
        }
        double total = 0.0;
        for (const PendingPair& pair : stat.pairs) {
            float milliseconds = 0.0f;
            checkCuda(
                cudaEventElapsedTime(&milliseconds, pair.start, pair.stop),
                "cudaEventElapsedTime(deferred)");
            total += static_cast<double>(milliseconds);
            eventPool().release(stat.device, pair.start);
            eventPool().release(stat.device, pair.stop);
        }
        // Match the historical C++ assignment exactly: each CUDA duration is
        // a float, the sum is evaluated in double by elapsedMilliseconds(),
        // then stored through a float local before crossing into Python.
        stat.stats_collector[py::str(stat.field)] =
            py::float_(static_cast<float>(total));
    }

    if (current_device != previous_device)
        checkCuda(cudaSetDevice(previous_device), "cudaSetDevice(restore)");
}

std::size_t DeferredRasterizerTimerCount()
{
    std::lock_guard<std::mutex> guard(pendingState().mutex);
    return pendingState().stats.size();
}
