// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The threads that read weights from the SSD, shared by the per-layer
// embedding tables (ple_ssd.mm) and the streamed experts (expert_stream.mm).

#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <system_error>
#include <thread>
#include <vector>

#if defined(__APPLE__)
#include <pthread.h>
#endif

namespace mtplx_engine {

// Persistent blocking-I/O threadpool for parallel random pread bursts (QD16/QD32).
// Unlike GCD's global concurrent queue, worker threads are ready immediately
// without waiting for workqueue overcommit ticks, and the calling thread always
// participates as worker 0 (zero wakeup latency on single-span reads).
class IoPool {
 public:
  static constexpr size_t kMaxThreads = 32;

  // Immortal singleton matching libdispatch global queue lifetime so process
  // exit never destroys mu_ while a detached stage_async block is running.
  static IoPool& instance() {
    static IoPool* pool = new IoPool();
    return *pool;
  }

  ~IoPool() = delete;
  IoPool(const IoPool&) = delete;
  IoPool& operator=(const IoPool&) = delete;

  template <typename Fn>
  void parallel_for(size_t count, size_t max_workers, Fn&& fn) {
    if (count == 0) {
      return;
    }
    const size_t workers = std::min(count, std::max<size_t>(1, max_workers));
    if (workers <= 1) {
      for (size_t i = 0; i < count; ++i) {
        fn(i);
      }
      return;
    }

    JobState job;
    job.run = [](void* raw, size_t idx) noexcept { (*static_cast<Fn*>(raw))(idx); };
    job.ctx = static_cast<void*>(&fn);
    job.count = count;
    job.helper_limit = std::min(workers - 1, kMaxThreads);

    bool queued = false;
    size_t wake_count = 0;
    bool wake_all = false;
    {
      std::lock_guard<std::mutex> lk(mu_);
      ensure_threads_locked(job.helper_limit);
      if (!threads_.empty()) {
        queue_.push_back(&job);
        queued = true;
        wake_count = std::min(job.helper_limit, threads_.size());
        wake_all = (wake_count >= threads_.size() && wake_count > 1);
      }
    }
    if (queued) {
      if (wake_all) {
        wake_cv_.notify_all();
      } else {
        for (size_t i = 0; i < wake_count; ++i) {
          wake_cv_.notify_one();
        }
      }
    }

    while (true) {
      const size_t idx = job.next_idx.fetch_add(1, std::memory_order_relaxed);
      if (idx >= count) {
        break;
      }
      fn(idx);
    }

    if (!queued) {
      return;
    }

    std::unique_lock<std::mutex> lk(mu_);
    erase_job_locked(&job);
    job.exhausted = true;
    if (job.active_helpers > 0) {
      job.caller_waiting = true;
      job.done_cv.wait(lk, [&]() { return job.active_helpers == 0; });
    }
  }

 private:
  struct JobState {
    void (*run)(void*, size_t) noexcept = nullptr;
    void* ctx = nullptr;
    size_t count = 0;
    size_t helper_limit = 0;
    size_t helpers_joined = 0;
    size_t active_helpers = 0;
    bool exhausted = false;
    bool caller_waiting = false;
    std::atomic<size_t> next_idx{0};
    std::condition_variable done_cv;
  };

  IoPool() = default;

  void ensure_threads_locked(size_t needed) {
    const size_t target = std::min(needed, kMaxThreads);
    while (threads_.size() < target) {
      try {
        threads_.emplace_back([this]() { worker_loop(); });
      } catch (const std::system_error&) {
        break;
      }
    }
  }

  void erase_job_locked(const JobState* job) noexcept {
    for (size_t i = 0; i < queue_.size(); ++i) {
      if (queue_[i] == job) {
        queue_.erase(queue_.begin() + static_cast<std::ptrdiff_t>(i));
        return;
      }
    }
  }

  JobState* claim_job_locked() noexcept {
    while (!queue_.empty()) {
      JobState* j = queue_.front();
      if (j->exhausted || j->helpers_joined >= j->helper_limit) {
        queue_.erase(queue_.begin());
        continue;
      }
      ++j->helpers_joined;
      ++j->active_helpers;
      if (j->helpers_joined >= j->helper_limit) {
        queue_.erase(queue_.begin());
      }
      return j;
    }
    return nullptr;
  }

  void worker_loop() {
#if defined(__APPLE__)
    ::pthread_setname_np("mtplx-ssd-io");
    ::pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
    std::unique_lock<std::mutex> lk(mu_);
    while (true) {
      JobState* job = claim_job_locked();
      if (job == nullptr) {
        wake_cv_.wait(lk, [&]() { return !queue_.empty(); });
        continue;
      }
      lk.unlock();
      while (true) {
        const size_t idx = job->next_idx.fetch_add(1, std::memory_order_relaxed);
        if (idx >= job->count) {
          break;
        }
        job->run(job->ctx, idx);
      }
      lk.lock();
      job->exhausted = true;
      erase_job_locked(job);
      --job->active_helpers;
      if (job->active_helpers == 0 && job->caller_waiting) {
        job->done_cv.notify_one();
      }
    }
  }

  std::mutex mu_;
  std::condition_variable wake_cv_;
  std::vector<JobState*> queue_;
  std::vector<std::thread> threads_;
};

} // namespace mtplx_engine
