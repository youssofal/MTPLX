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
// A model that routes after its attention has nothing long to hide the answer
// behind. It raises a turn of its own for the next router's guess, between the
// question and the wait, and the service stays awake for it.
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
#include <optional>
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
  uint64_t late = 0;  // turns whose answer had to wait for the SSD
  uint64_t serve_ns = 0;  // from the router's signal to the answer
  uint64_t waited_ns = 0;  // about how long the GPU stood still for those answers
  uint64_t early = 0;  // experts ordered ahead of their layer's turn
  uint64_t early_right = 0;  // of those, picked by it
  uint64_t early_dropped = 0;  // of the others, taken off the list unread
  uint64_t bulk_misses = 0;  // experts read by load() and fetch()
  uint64_t bulk_waited_ns = 0;  // how long their caller stood still for them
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
    std::vector<int> array_of;  // which of a layer's slot arrays holds a part; parts that share one follow each other
    std::vector<std::string> files;
    std::vector<int32_t> file_of;  // [layer][expert][part]
    std::vector<int64_t> offset_of;  // same order
    // Outputs and input channels of an expert's second matrix when the slots
    // are to hold the kernels' layout (expert_layout.h); 0 for the pack's own.
    int outputs = 0;
    int channels = 0;
    bool uncached = false;  // read around the page cache
    float keep = 0.9f;  // how much of an expert's score survives one turn
    int row_picks = 1;  // experts a row picks, best first
    int named = 1;  // how many of those are worth reading when a layer is only guessed
    bool awake = false;  // for a model that hides nothing behind its questions: be awake when the next one comes
  };

  // `slots[layer * arrays + array]` is an evaluated array whose first axis is the
  // layer's slot count. The last group of arrays is the stage: places every layer
  // shares, for experts a prompt needs once.
  static std::shared_ptr<ExpertBank> open(Spec spec, std::vector<mx::array> slots);
  ~ExpertBank();

  // int32 [2 * layers, 5, kMaxPicks], see kBoxInts. The second half is for turns that
  // only name what a layer will likely pick: `expert_ask` on layer `layers + l`.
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
  // Ages a layer's scores by `turns` rounds, adds what those rounds used and
  // returns the score of every expert. Nothing is being read into the layer then.
  std::vector<double> note(
      int layer, const std::vector<int32_t>& experts, const std::vector<float>& weight, int turns);
  // Starts reading experts of a layer into its own slots `to`, or into those
  // places of the stage, and returns at once. The GPU is through with what is there.
  void fetch(
      int layer, const std::vector<int32_t>& experts, const std::vector<int32_t>& to, bool staged);
  // Blocks until they have arrived.
  void await(int layer, const std::vector<int32_t>& experts);
  // While on, a turn is answered with experts that are in memory, whichever it picked:
  // the text is invented and must not push out what people need.
  void rehearse(bool on);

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
    std::vector<uint8_t*> parts;  // where each part of slot 0 begins
    std::vector<int32_t> slot_of;  // by expert
    std::vector<int32_t> expert_in;  // by slot
    // How often an expert was used, recent rounds counting most. Scores are
    // kept in units of `unit`, which grows every turn: ageing 512 of them is
    // one multiplication, and the lowest is still the lowest.
    std::vector<double> score;
    double unit = 1.0;
    std::vector<uint32_t> held;  // by expert: the turn that needs it in place
    std::vector<uint32_t> likely;  // by expert: the turn it was named ahead for
    std::vector<int32_t> early;  // ordered ahead for the coming turn
    uint32_t turn = 0;
    uint64_t last_ticket = 0;
    double usual_ns = 0;  // from its signal to the next layer's when nothing waits
  };
  struct Ticket {
    uint64_t value = 0;
    int layer = 0;
    int count = 0;
    bool rehearsed = false;
  };
  struct Miss {
    int expert = 0;
    int slot = 0;
  };
  // A part of one expert for one reader.
  struct Piece {
    int layer = 0;
    int expert = 0;
    int into = 0;  // the layer whose slots take it, or the stage
    int slot = 0;
    int of = 0;  // pieces this expert was cut into
    int fd = -1;
    uint64_t file_at = 0;
    uint64_t at = 0;  // in the expert's own bytes, parts one after another
    uint64_t bytes = 0;
  };

  ExpertBank(Spec spec, std::vector<mx::array> slots);
  void run();
  bool serve(const Ticket& ticket);
  void answer(const Ticket& ticket);
  void tell(const Ticket& ticket);
  void order_ahead(int index, const int32_t* guess, int count);
  void next_turn(Layer& layer, int turns);
  int evict(int index, uint32_t turn);
  bool place(int index, std::vector<Miss>& misses, uint32_t turn);
  void order(int index, const std::vector<Miss>& misses, bool early, bool staged = false);
  void turns_first();
  void settle(int index);
  bool here(int index, const std::vector<int32_t>& experts);
  bool arrive(int index, const std::vector<int32_t>& experts);
  bool arrive_listening(int index, const std::vector<int32_t>& experts);
  void read_pieces();
  void read_piece(const Piece& piece);
  std::atomic<int32_t>& left(int index, int expert) {
    return left_[(size_t)index * (size_t)spec_.experts + (size_t)expert];
  }
  uint64_t cut(uint64_t limit) const;
  void store(size_t part, const uint8_t* from, uint8_t* to, uint64_t bytes) const;
  void fail(const std::string& why);

  Spec spec_;
  std::vector<mx::array> arrays_;  // keeps the slots alive
  std::vector<uint64_t> part_at_;  // where each part starts in an expert's bytes
  std::vector<uint64_t> stride_;  // by part: from its place in one slot to that in the next
  std::vector<uint64_t> unit_;  // a part can only be rearranged in whole units
  std::vector<int> fds_;
  std::vector<Layer> layers_;  // the last one is the stage
  mx::array mailbox_;
  int32_t* box_ = nullptr;
  id<MTLSharedEvent> asked_ = nil;
  id<MTLSharedEvent> ready_ = nil;

  std::mutex state_mutex_;  // residency
  std::mutex queue_mutex_;
  std::condition_variable queue_cv_;
  std::deque<Ticket> queue_;
  uint64_t next_value_ = 0;
  uint64_t told_ = 0;  // the last guess that was taken before its place in the queue
  bool rehearsing_ = false;
  std::atomic<bool> stop_{false};
  std::thread service_;
  std::vector<Miss> misses_;  // scratch of the service thread
  std::vector<int32_t> wanted_;

  // The readers' list: what the GPU waits for, then what it will likely want.
  std::mutex pieces_mutex_;
  std::condition_variable pieces_cv_;
  std::condition_variable arrived_cv_;
  std::deque<Piece> urgent_;
  std::deque<Piece> early_;
  std::unique_ptr<std::atomic<int32_t>[]> left_;  // by layer and expert: pieces not yet in its slot
  std::vector<std::thread> readers_;

  mutable std::mutex stats_mutex_;
  ExpertStats stats_;
  std::string error_;
  std::atomic<bool> failed_{false};
};

// The two graph operations around a layer's experts.
//
// `expert_ask` copies the kernel's own list of experts, `jobs` (each once, the
// places it does not need hold anything), `picks` (by row and rank, as many
// places) and `guess` (the next layer's likely picks, as many places) into the
// mailbox and raises the event; its result only carries the ordering. Anything
// in `after` is encoded first. The GPU is through with the pass before by then:
// the answer may overwrite the slots that one read.
// `expert_take` waits for the answer and returns [2, places]: the slot of every
// job and of every pick. Anything in `after` is encoded before the wait.
mx::array expert_ask(
    const std::shared_ptr<ExpertBank>& bank,
    int layer,
    const mx::array& jobs,
    const mx::array& picks,
    const mx::array& guess,
    const std::vector<mx::array>& after = {});
mx::array expert_take(
    const std::shared_ptr<ExpertBank>& bank,
    int layer,
    const mx::array& asked,
    const std::vector<mx::array>& after);

// An array whose value comes later: the steps of a long prompt go through a
// layer's experts together, so each step's graph is built before its experts
// have run. `value` is set before anything that needs the array is evaluated.
struct LaterValue {
  std::optional<mx::array> value;
};
mx::array expert_later(const std::shared_ptr<LaterValue>& later, mx::Shape shape, mx::Dtype dtype);

}  // namespace mtplx_engine
