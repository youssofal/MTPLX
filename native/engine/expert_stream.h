// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// Experts that do not fit in memory.
//
// Every routed layer keeps a fixed number of slots in GPU-visible memory. A
// slot holds one expert in the order the expert kernels read it, so a kernel
// that is handed slot numbers instead of expert numbers computes the same
// bits as the fully resident model.
//
// A layer's turn, in the order the GPU runs it:
//
//   router          writes the picked expert ids into the mailbox, then raises
//                   the `asked` event
//   (the layer's attention and shared expert run here: this is the time the
//   reads are hidden behind)
//   next router     shown this layer's input, names the experts the next layer
//                   will most likely pick; the service reads those early
//   wait            for the `ready` event
//   experts         read the slot numbers the service thread left in the mailbox
//
// The whole round is encoded and committed once. Nothing returns to Python and
// no command buffer is split: the service thread answers the two events.

#pragma once

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "mlx/array.h"

namespace mtplx_engine {

namespace mx = mlx::core;

// Kernel names the executor recognises in a recording.
inline constexpr const char* kExpertAskKernel = "custom_kernel_mtplx_expert_ask";
inline constexpr const char* kExpertTakeKernel = "custom_kernel_mtplx_expert_take";

struct ExpertStats {
  uint64_t turns = 0;  // layer turns answered
  uint64_t picks = 0;  // distinct experts asked for
  uint64_t misses = 0;  // of those, read from the SSD
  uint64_t bytes = 0;
  uint64_t late = 0;  // turns whose answer left after reading at least one expert
  uint64_t serve_ns = 0;  // from the router's signal to the answer
  uint64_t read_ns = 0;
  uint64_t guessed = 0;  // experts read early for the next layer
  uint64_t guessed_right = 0;  // of those, picked by it
  uint64_t bulk_misses = 0;  // experts read by load()
  uint64_t bulk_read_ns = 0;
};

class ExpertBank : public std::enable_shared_from_this<ExpertBank> {
 public:
  // Most picks one turn can carry: 32 rows of 10.
  static constexpr int kMaxPicks = 320;
  // A layer's part of the mailbox: experts by job, experts by pick (written by
  // the GPU), the slots of both (written by the service), and the GPU's guess at
  // the next layer's experts.
  static constexpr int kBoxInts = 5 * kMaxPicks;

  struct Spec {
    int layers = 0;
    int experts = 0;
    std::vector<uint64_t> part_bytes;  // bytes of each part of one expert
    std::vector<std::string> files;
    std::vector<int32_t> file_of;  // [layer][expert][part]
    std::vector<int64_t> offset_of;  // same order
    // Outputs and input channels of an expert's second matrix when the slots
    // are to hold the kernels' layout (expert_layout.h); 0 for the pack's own.
    int outputs = 0;
    int channels = 0;
    bool uncached = false;  // read around the page cache
    float keep = 0.9f;  // how much of an expert's score survives one turn
  };

  // `slots[layer * parts + part]` is an evaluated array whose first axis is the
  // layer's slot count.
  static std::shared_ptr<ExpertBank> open(Spec spec, std::vector<mx::array> slots);
  ~ExpertBank();

  // int32 [layers, 5, kMaxPicks], see kBoxInts.
  const mx::array& mailbox() const {
    return mailbox_;
  }
  int slots(int layer) const {
    return layers_[(size_t)layer].slots;
  }

  // GPU side, called while encoding and in the order the GPU will run them.
  // `asks` ends a layer's router pass, `waits` opens its expert pass.
  void encode_ask(id<MTLCommandBuffer> buffer, int layer, int count);
  void encode_wait(id<MTLCommandBuffer> buffer, int layer);

  // Host side, for wide prompt passes: makes `wanted` resident and returns
  // their slots. Experts in `busy` may still be read by the GPU and stay.
  // `weight[i]` is how often this pass uses wanted[i].
  std::vector<int32_t> load(
      int layer,
      const std::vector<int32_t>& wanted,
      const std::vector<float>& weight,
      const std::vector<int32_t>& busy);
  // Slot of every expert of a layer, -1 when it is on the SSD.
  std::vector<int32_t> resident(int layer);
  // Ages a layer's scores by `turns` rounds and adds what those rounds used.
  void note(
      int layer, const std::vector<int32_t>& experts, const std::vector<float>& weight, int turns);

  ExpertStats stats() const;
  // Empty, or why an expert could not be read. Sticky: answers are wrong from then on.
  std::string error() const;

  // The bank whose mailbox is `buffer`, or null.
  static std::shared_ptr<ExpertBank> of_mailbox(const void* buffer);
  static int layer_of_ask(uint64_t offset);
  static int layer_of_take(uint64_t offset);

 private:
  struct Layer {
    int slots = 0;
    std::vector<uint8_t*> parts;
    std::vector<int32_t> slot_of;  // by expert
    std::vector<int32_t> expert_in;  // by slot
    // How often an expert was used, recent rounds counting most. Scores are
    // kept in units of `unit`, which grows every turn: ageing 512 of them is
    // one multiplication, and the lowest is still the lowest.
    std::vector<double> score;
    double unit = 1.0;
    std::vector<uint32_t> held;  // by expert: the turn that needs it in place
    std::vector<uint32_t> likely;  // by expert: the turn it was named ahead for
    std::vector<int32_t> early;  // read ahead for the coming turn
    uint32_t turn = 0;
    uint64_t last_ticket = 0;
  };
  struct Ticket {
    uint64_t value = 0;
    int layer = 0;
    int count = 0;
  };
  struct Miss {
    int expert = 0;
    int slot = 0;
  };

  ExpertBank(Spec spec, std::vector<mx::array> slots);
  void run();
  void serve(const Ticket& ticket);
  void read_ahead(const Ticket& ticket);
  void next_turn(Layer& layer, int turns);
  int evict(Layer& layer, uint32_t turn);
  void read(const Layer& layer, int layer_index, const std::vector<Miss>& misses);
  uint64_t cut(uint64_t limit) const;
  void store(size_t part, const uint8_t* from, uint8_t* to, uint64_t bytes) const;
  void fail(const std::string& why);

  Spec spec_;
  std::vector<mx::array> arrays_;  // keeps the slots alive
  std::vector<uint64_t> part_at_;  // where each part starts in an expert's bytes
  std::vector<uint64_t> unit_;  // a part can only be rearranged in whole units
  std::vector<int> fds_;
  std::vector<Layer> layers_;
  mx::array mailbox_;
  int32_t* box_ = nullptr;
  id<MTLSharedEvent> asked_ = nil;
  id<MTLSharedEvent> ready_ = nil;

  std::mutex state_mutex_;  // residency
  std::mutex queue_mutex_;
  std::condition_variable queue_cv_;
  std::deque<Ticket> queue_;
  uint64_t next_value_ = 0;
  std::atomic<bool> stop_{false};
  std::thread service_;
  std::vector<Miss> misses_;  // scratch of the service thread

  mutable std::mutex stats_mutex_;
  ExpertStats stats_;
  std::string error_;
  std::atomic<bool> failed_{false};
};

// The two graph operations around a layer's experts.
//
// `expert_ask` copies the experts to load, `jobs` (each once, -1 for unused
// places), `picks` (by row and rank, as many places) and `guess` (the next
// layer's likely picks, as many places) into the mailbox and raises the event;
// its result only carries the ordering. The GPU is through with everything in
// `after` by then: the answer may overwrite the slots it read.
// `expert_take` waits for the answer and returns [2, places]: the slot of every
// job and of every pick. Anything in `after` is encoded before the wait.
mx::array expert_ask(
    const std::shared_ptr<ExpertBank>& bank,
    int layer,
    const mx::array& jobs,
    const mx::array& picks,
    const mx::array& guess,
    const std::vector<mx::array>& after);
mx::array expert_take(
    const std::shared_ptr<ExpertBank>& bank,
    int layer,
    const mx::array& asked,
    const std::vector<mx::array>& after);

}  // namespace mtplx_engine
