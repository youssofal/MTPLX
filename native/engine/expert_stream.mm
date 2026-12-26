// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0

#import "expert_stream.h"

#include "expert_layout.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <mach/mach_time.h>
#include <mach/thread_act.h>
#include <mach/thread_policy.h>
#include <pthread.h>
#include <stdexcept>
#include <sys/uio.h>
#include <unistd.h>
#include <unordered_map>

#include "mlx/allocator.h"
#include "mlx/backend/metal/device.h"
#include "mlx/ops.h"
#include "mlx/primitives.h"
#include "mlx/transforms.h"
#include "mlx/utils.h"

namespace mtplx_engine {
namespace {

// Six reads of one Nano expert keep the SSD's queue full for a single miss.
constexpr uint64_t kReadBytes = 38 * 16384;
constexpr uint64_t kBlock = 4096;
constexpr int kReaders = 16;
// How long the service stays awake for the next layer's question: more than a layer takes, less than
// the pause between rounds. Waking up takes some 50 us, and a round has fifty questions.
constexpr uint64_t kAwakeNs = 2'000'000;

uint64_t now_ns() {
  return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

// The scheduling class of audio programs, for the threads of a model whose GPU waits for every answer.
// One that watches for the GPU looks busy to macOS, which on a loaded Mac hands its core to others for
// milliseconds: longer than a whole round's answers take. It blocks between rounds.
void real_time() {
  mach_timebase_info_data_t base;
  mach_timebase_info(&base);
  const double ms = 1e6 * base.denom / base.numer;
  thread_time_constraint_policy_data_t policy{(uint32_t)(2 * ms), (uint32_t)ms, (uint32_t)(2 * ms), 1};
  thread_policy_set(pthread_mach_thread_np(pthread_self()), THREAD_TIME_CONSTRAINT_POLICY,
                    (thread_policy_t)&policy, THREAD_TIME_CONSTRAINT_POLICY_COUNT);
}

std::mutex g_banks_mutex;
std::unordered_map<const void*, std::weak_ptr<ExpertBank>>& banks() {
  static auto* map = new std::unordered_map<const void*, std::weak_ptr<ExpertBank>>();
  return *map;
}

// The calling reader's own page-aligned block.
uint8_t* scratch() {
  struct Block {
    uint8_t* data = nullptr;
    Block() {
      void* p = nullptr;
      if (posix_memalign(&p, 16384, kReadBytes + 2 * kBlock) == 0) {
        data = (uint8_t*)p;
      }
    }
    ~Block() {
      std::free(data);
    }
  };
  thread_local Block block;
  return block.data;
}

bool read_all(int fd, uint8_t* to, uint64_t bytes, uint64_t offset, std::string* why) {
  uint64_t done = 0;
  while (done < bytes) {
    const ssize_t got = ::pread(fd, to + done, bytes - done, (off_t)(offset + done));
    if (got > 0) {
      done += (uint64_t)got;
    } else if (got == 0) {
      *why = "the pack ends too early";
      return false;
    } else if (errno != EINTR) {
      *why = std::strerror(errno);
      return false;
    }
  }
  return true;
}

// 320 is ExpertBank::kMaxPicks.
constexpr auto kAskSource = R"(
    #include <metal_stdlib>
    using namespace metal;
    kernel void KERNEL(device const int* jobs [[buffer(0)]], device int* box [[buffer(1)]],
                       device const int* picks [[buffer(2)]], device const int* guess [[buffer(3)]],
                       uint i [[thread_position_in_grid]]) {
      box[i] = jobs[i];
      box[320 + i] = picks[i];
      box[1280 + i] = guess[i];
    }
)";
constexpr auto kTakeSource = R"(
    #include <metal_stdlib>
    using namespace metal;
    kernel void KERNEL(device const int* box [[buffer(0)]], device int* slots [[buffer(1)]],
                       uint i [[thread_position_in_grid]], uint n [[threads_per_grid]]) {
      slots[i] = box[i];
      slots[n + i] = box[320 + i];
    }
)";

MTL::ComputePipelineState* mail_kernel(mx::Stream stream, const char* name, const char* text) {
  auto& device = mx::metal::device(stream.device);
  const std::string kernel(name);
  auto* library = device.get_library(kernel, [&kernel, text] {
    std::string source(text);
    return source.replace(source.find("KERNEL"), 6, kernel);
  });
  return device.get_kernel(kernel, library);
}

class ExpertAsk final : public mx::UnaryPrimitive {
 public:
  ExpertAsk(mx::Stream stream, std::shared_ptr<ExpertBank> bank, int layer)
      : UnaryPrimitive(stream), bank_(std::move(bank)), layer_(layer) {}
  const char* name() const override {
    return kExpertAskKernel;
  }
  bool is_equivalent(const mx::Primitive&) const override {
    return false;
  }
  std::vector<mx::Shape> output_shapes(const std::vector<mx::array>& inputs) override {
    return {inputs[0].shape()};
  }
  void eval_cpu(const std::vector<mx::array>&, mx::array&) override {
    throw std::invalid_argument("Streamed experts need the GPU");
  }
  void eval_gpu(const std::vector<mx::array>& inputs, mx::array& out) override {
    const int count = (int)inputs[0].size();
    mx::array::Flags flags{};
    flags.contiguous = flags.row_contiguous = flags.col_contiguous = true;
    out.copy_shared_buffer(
        inputs[3], {1}, flags, (size_t)count, (int64_t)layer_ * ExpertBank::kBoxInts);
    auto& encoder = mx::metal::get_command_encoder(stream());
    encoder.set_compute_pipeline_state(mail_kernel(stream(), kExpertAskKernel, kAskSource));
    encoder.set_input_array(inputs[0], 0);
    encoder.set_output_array(out, 1);
    encoder.set_input_array(inputs[1], 2);
    encoder.set_input_array(inputs[2], 3);
    encoder.dispatch_threads(MTL::Size(count, 1, 1), MTL::Size(std::min(count, 32), 1, 1));
    encoder.end_encoding();
    bank_->encode_ask((__bridge id<MTLCommandBuffer>)encoder.get_command_buffer(), layer_, count);
  }

 private:
  std::shared_ptr<ExpertBank> bank_;
  int layer_;
};

class ExpertTake final : public mx::UnaryPrimitive {
 public:
  ExpertTake(mx::Stream stream, std::shared_ptr<ExpertBank> bank, int layer)
      : UnaryPrimitive(stream), bank_(std::move(bank)), layer_(layer) {}
  const char* name() const override {
    return kExpertTakeKernel;
  }
  bool is_equivalent(const mx::Primitive&) const override {
    return false;
  }
  std::vector<mx::Shape> output_shapes(const std::vector<mx::array>& inputs) override {
    return {{2, inputs[0].shape(0)}};
  }
  void eval_cpu(const std::vector<mx::array>&, mx::array&) override {
    throw std::invalid_argument("Streamed experts need the GPU");
  }
  void eval_gpu(const std::vector<mx::array>& inputs, mx::array& out) override {
    const int count = (int)inputs[0].size();
    out.set_data(mx::allocator::malloc(out.nbytes()));
    auto& encoder = mx::metal::get_command_encoder(stream());
    encoder.end_encoding();
    bank_->encode_wait((__bridge id<MTLCommandBuffer>)encoder.get_command_buffer(), layer_);
    encoder.set_compute_pipeline_state(mail_kernel(stream(), kExpertTakeKernel, kTakeSource));
    encoder.set_input_array(inputs[0], 0, (int64_t)2 * ExpertBank::kMaxPicks * sizeof(int32_t));
    encoder.set_output_array(out, 1);
    encoder.dispatch_threads(MTL::Size(count, 1, 1), MTL::Size(std::min(count, 32), 1, 1));
  }

 private:
  std::shared_ptr<ExpertBank> bank_;
  int layer_;
};

class ExpertLater final : public mx::Primitive {
 public:
  ExpertLater(mx::Stream stream, std::shared_ptr<LaterValue> later)
      : Primitive(stream), later_(std::move(later)) {}
  const char* name() const override {
    return "ExpertLater";
  }
  void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>& outputs) override {
    share(outputs[0]);
  }
  void eval_gpu(const std::vector<mx::array>&, std::vector<mx::array>& outputs) override {
    share(outputs[0]);
  }

 private:
  void share(mx::array& out) {
    if (!later_->value || later_->value->shape() != out.shape() ||
        later_->value->dtype() != out.dtype() || later_->value->status() == mx::array::Status::unscheduled) {
      throw std::runtime_error("A prompt step was evaluated before its experts had run");
    }
    out.copy_shared_buffer(*later_->value);
    later_->value.reset();
  }
  std::shared_ptr<LaterValue> later_;
};

}  // namespace

mx::array expert_later(const std::shared_ptr<LaterValue>& later, mx::Shape shape, mx::Dtype dtype) {
  auto stream = mx::default_stream(mx::default_device());
  return mx::array(std::move(shape), dtype, std::make_shared<ExpertLater>(stream, later), {});
}

mx::array expert_ask(
    const std::shared_ptr<ExpertBank>& bank,
    int layer,
    const mx::array& jobs,
    const mx::array& picks,
    const mx::array& guess,
    const std::vector<mx::array>& after) {
  if (jobs.size() < 1 || jobs.size() > ExpertBank::kMaxPicks || jobs.ndim() != 1 ||
      jobs.itemsize() != 4 || picks.shape() != jobs.shape() || picks.itemsize() != 4 ||
      guess.shape() != jobs.shape() || guess.itemsize() != 4) {
    throw std::invalid_argument("Expected three rows of up to 320 expert ids, 32-bit integers");
  }
  auto stream = mx::default_stream(mx::default_device());
  std::vector<mx::array> inputs{
      mx::contiguous(jobs, false, stream), mx::contiguous(picks, false, stream),
      mx::contiguous(guess, false, stream), bank->mailbox()};
  inputs.insert(inputs.end(), after.begin(), after.end());
  return mx::array(jobs.shape(), mx::int32, std::make_shared<ExpertAsk>(stream, bank, layer), std::move(inputs));
}

mx::array expert_take(
    const std::shared_ptr<ExpertBank>& bank,
    int layer,
    const mx::array& asked,
    const std::vector<mx::array>& after) {
  std::vector<mx::array> inputs{asked};
  inputs.insert(inputs.end(), after.begin(), after.end());
  auto stream = mx::default_stream(mx::default_device());
  return mx::array(
      {2, asked.shape(0)}, mx::int32, std::make_shared<ExpertTake>(stream, bank, layer),
      std::move(inputs));
}

// ---------------------------------------------------------------- the bank

std::shared_ptr<ExpertBank> ExpertBank::open(Spec spec, std::vector<mx::array> slots) {
  std::shared_ptr<ExpertBank> bank(new ExpertBank(std::move(spec), std::move(slots)));
  std::lock_guard lock(g_banks_mutex);
  banks()[bank->mailbox_.buffer().ptr()] = bank;
  return bank;
}

ExpertBank::ExpertBank(Spec spec, std::vector<mx::array> slots)
    : spec_(std::move(spec)),
      arrays_(std::move(slots)),
      mailbox_(mx::full({2 * spec_.layers, 5, kMaxPicks}, -1, mx::int32)) {
  const size_t parts = spec_.part_bytes.size();
  const size_t entries = (size_t)spec_.layers * (size_t)spec_.experts * parts;
  const size_t arrays = spec_.array_of.empty() ? 0 : (size_t)spec_.array_of.back() + 1;
  if (parts == 0 || spec_.layers < 1 || spec_.row_picks < 1 || spec_.named > spec_.row_picks ||
      spec_.array_of.size() != parts || spec_.array_of.front() != 0 ||
      arrays_.size() != ((size_t)spec_.layers + 1) * arrays ||
      spec_.file_of.size() != entries || spec_.offset_of.size() != entries) {
    throw std::invalid_argument("The expert table does not match the slots");
  }
  uint64_t at = 0;
  std::vector<uint64_t> slot_at;  // where a part begins in its array's slot
  std::vector<uint64_t> slot_bytes(arrays, 0);
  for (size_t p = 0; p < parts; ++p) {
    part_at_.push_back(at);
    at += spec_.part_bytes[p];
    if (p > 0 && spec_.array_of[p] != spec_.array_of[p - 1] && spec_.array_of[p] != spec_.array_of[p - 1] + 1) {
      throw std::invalid_argument("The parts of an expert are not in the order of their arrays");
    }
    slot_at.push_back(slot_bytes[(size_t)spec_.array_of[p]]);
    slot_bytes[(size_t)spec_.array_of[p]] += spec_.part_bytes[p];
  }
  part_at_.push_back(at);
  unit_.assign(parts, 1);
  if (spec_.outputs > 0) {
    const uint64_t slice = 256 * (uint64_t)spec_.channels;  // weights of 256 outputs
    unit_ = {16, 1, slice / 2, slice / 32};
    if (parts != 4 || spec_.part_bytes[2] != (uint64_t)spec_.outputs / 256 * unit_[2] ||
        spec_.part_bytes[3] != (uint64_t)spec_.outputs / 256 * unit_[3] ||
        spec_.part_bytes[0] % 16 != 0 || unit_[2] > kReadBytes) {
      throw std::invalid_argument("Experts of this size have no kernel layout");
    }
  }
  mx::eval(mailbox_);
  box_ = mailbox_.data<int32_t>();
  layers_.resize((size_t)spec_.layers + 1);
  for (int a : spec_.array_of) {
    stride_.push_back(slot_bytes[(size_t)a]);
  }
  for (int l = 0; l <= spec_.layers; ++l) {
    Layer& layer = layers_[(size_t)l];
    layer.slots = arrays_[(size_t)l * arrays].shape(0);
    for (size_t p = 0; p < parts; ++p) {
      const size_t a = (size_t)spec_.array_of[p];
      mx::array& array = arrays_[(size_t)l * arrays + a];
      if (array.shape(0) != layer.slots || !array.flags().row_contiguous ||
          array.nbytes() != (size_t)layer.slots * slot_bytes[a]) {
        throw std::invalid_argument("An expert slot array has the wrong size");
      }
      layer.parts.push_back(array.data<uint8_t>() + slot_at[p]);
    }
    layer.slot_of.assign((size_t)spec_.experts, -1);
    layer.expert_in.assign((size_t)layer.slots, -1);
    layer.score.assign((size_t)spec_.experts, 0.0);
    layer.held.assign((size_t)spec_.experts, 0);
    layer.likely.assign((size_t)spec_.experts, 0);
  }
  for (const std::string& path : spec_.files) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
      const std::string why = std::strerror(errno);
      for (int open_fd : fds_) {
        ::close(open_fd);
      }
      throw std::runtime_error("Cannot open " + path + ": " + why);
    }
    // Experts are picked at random: reading ahead only fetches the wrong ones.
    ::fcntl(fd, F_RDAHEAD, 0);
    if (spec_.uncached) {
      ::fcntl(fd, F_NOCACHE, 1);
    }
    fds_.push_back(fd);
  }
  id<MTLDevice> device =
      (__bridge id<MTLDevice>)mx::metal::device(mx::Device::gpu).mtl_device();
  asked_ = [device newSharedEvent];
  ready_ = [device newSharedEvent];
  misses_.reserve(kMaxPicks);
  wanted_.reserve(kMaxPicks);
  left_ = std::make_unique<std::atomic<int32_t>[]>((size_t)spec_.layers * (size_t)spec_.experts);
  for (int i = 0; i < kReaders; ++i) {
    readers_.emplace_back([this] { read_pieces(); });
  }
  service_ = std::thread([this] { run(); });
}

ExpertBank::~ExpertBank() {
  {
    std::lock_guard lock(g_banks_mutex);
    banks().erase(mailbox_.buffer().ptr());
  }
  {
    std::lock_guard lock(queue_mutex_);
    stop_.store(true);
  }
  queue_cv_.notify_all();
  {
    std::lock_guard lock(pieces_mutex_);  // nobody is between its check and its wait
  }
  pieces_cv_.notify_all();
  arrived_cv_.notify_all();
  if (service_.joinable()) {
    service_.join();
  }
  for (std::thread& reader : readers_) {
    reader.join();
  }
  for (int fd : fds_) {
    ::close(fd);
  }
}

std::shared_ptr<ExpertBank> ExpertBank::of_mailbox(const void* buffer) {
  std::lock_guard lock(g_banks_mutex);
  auto found = banks().find(buffer);
  return found == banks().end() ? nullptr : found->second.lock();
}

int ExpertBank::layer_of_ask(uint64_t offset) {
  return (int)(offset / (kBoxInts * sizeof(int32_t)));
}

int ExpertBank::layer_of_take(uint64_t offset) {
  return layer_of_ask(offset);  // both lie in the layer's own part
}

void ExpertBank::encode_ask(id<MTLCommandBuffer> buffer, int layer, int count) {
  uint64_t value = 0;
  {
    std::lock_guard lock(queue_mutex_);
    value = ++next_value_;
    if (layer < spec_.layers) {
      layers_[(size_t)layer].last_ticket = value;
    }
    queue_.push_back(Ticket{value, layer, count, rehearsing_});
  }
  queue_cv_.notify_one();
  [buffer encodeSignalEvent:asked_ value:value];
}

void ExpertBank::encode_wait(id<MTLCommandBuffer> buffer, int layer) {
  uint64_t value = 0;
  {
    std::lock_guard lock(queue_mutex_);
    value = layers_[(size_t)layer].last_ticket;
  }
  [buffer encodeWaitForEvent:ready_ value:value];
}

void ExpertBank::run() {
  ::pthread_setname_np("mtplx-experts");
  ::pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
  if (spec_.awake) {
    real_time();
  }
  int before = -1;  // the layer that asked last, when, and whether it had to wait
  uint64_t before_at = 0;
  bool before_waited = false;
  uint64_t awake_until = 0;
  while (true) {
    Ticket ticket;
    {
      std::unique_lock lock(queue_mutex_);
      queue_cv_.wait(lock, [&] { return stop_.load() || !queue_.empty(); });
      if (stop_.load()) {
        return;
      }
      ticket = queue_.front();
    }
    // Tickets are answered in the order they were encoded, which is the order
    // the GPU raises them. One that was encoded and never committed is passed
    // by the next that was: the event only counts up.
    while (asked_.signaledValue < ticket.value) {
      if (stop_.load()) {
        return;
      }
      if (now_ns() < awake_until) {
        __asm__ volatile("isb sy");  // rests the core for some 10 ns
      } else {
        [asked_ waitUntilSignaledValue:ticket.value timeoutMS:100];
      }
    }
    const uint64_t raised = now_ns();
    if (ticket.layer >= spec_.layers) {  // only names what a layer will likely pick
      if (ticket.value > told_) {
        tell(ticket);
      }
      ready_.signaledValue = ticket.value;
      awake_until = spec_.awake ? now_ns() + kAwakeNs : 0;
      std::lock_guard lock(queue_mutex_);
      queue_.pop_front();
      queue_cv_.notify_all();
      continue;
    }
    if (before >= 0 && ticket.layer > before) {  // a layer with all of its experts asks nothing
      double& usual = layers_[(size_t)before].usual_ns;
      const double took = (double)(raised - before_at);
      if (!before_waited) {
        usual = usual == 0 ? took : 0.9 * usual + 0.1 * took;
      } else if (usual > 0 && took > usual) {
        std::lock_guard lock(stats_mutex_);
        stats_.waited_ns += (uint64_t)(took - usual);
      }
    }
    before_waited = serve(ticket);
    ready_.signaledValue = ticket.value;
    awake_until = spec_.awake ? now_ns() + kAwakeNs : 0;
    before = ticket.layer;
    before_at = raised;
    {
      std::lock_guard lock(queue_mutex_);
      queue_.pop_front();
    }
    queue_cv_.notify_all();
  }
}

void ExpertBank::next_turn(Layer& layer, int turns) {
  layer.turn += 1;
  layer.unit /= std::pow((double)spec_.keep, turns);
  if (layer.unit > 1e200) {
    for (double& score : layer.score) {
      score /= layer.unit;
    }
    layer.unit = 1.0;
  }
}

// The free slot, or the one whose expert has the lowest score. An expert that
// `turn` needs, or was named for it ahead, or is still being read, stays.
int ExpertBank::evict(int index, uint32_t turn) {
  Layer& layer = layers_[(size_t)index];
  int best = -1;
  double lowest = 0.0;
  for (int s = 0; s < layer.slots; ++s) {
    const int expert = layer.expert_in[(size_t)s];
    if (expert < 0) {
      return s;
    }
    if (layer.held[(size_t)expert] == turn || layer.likely[(size_t)expert] == turn ||
        left(index, expert).load(std::memory_order_acquire) > 0) {
      continue;
    }
    const double score = layer.score[(size_t)expert];
    if (best < 0 || score < lowest) {
      best = s;
      lowest = score;
    }
  }
  if (best >= 0) {
    layer.slot_of[(size_t)layer.expert_in[(size_t)best]] = -1;
    layer.expert_in[(size_t)best] = -1;
  }
  return best;
}

// Finds a slot for every miss; false when the layer has no more to give, and
// `misses` is cut to those that got one.
bool ExpertBank::place(int index, std::vector<Miss>& misses, uint32_t turn) {
  Layer& layer = layers_[(size_t)index];
  for (size_t i = 0; i < misses.size(); ++i) {
    const int slot = evict(index, turn);
    if (slot < 0) {
      misses.resize(i);
      return false;
    }
    misses[i].slot = slot;
    layer.expert_in[(size_t)slot] = misses[i].expert;
    layer.slot_of[(size_t)misses[i].expert] = slot;
  }
  return true;
}

// One layer's turn; true when the answer had to wait for the SSD.
bool ExpertBank::serve(const Ticket& ticket) {
  const uint64_t start = now_ns();
  std::lock_guard lock(state_mutex_);
  if (ticket.rehearsed) {
    answer(ticket);
    return false;
  }
  Layer& layer = layers_[(size_t)ticket.layer];
  // The picks, not the jobs: how a kernel fills the places of its job list it does not need is its own affair.
  const int32_t* picks = box_ + (size_t)ticket.layer * kBoxInts + kMaxPicks;
  next_turn(layer, 1);
  misses_.clear();
  wanted_.clear();
  for (int i = 0; i < ticket.count; ++i) {
    const int expert = picks[i];
    if (expert < 0 || expert >= spec_.experts || layer.held[(size_t)expert] == layer.turn) {
      continue;
    }
    layer.score[(size_t)expert] += layer.unit;
    layer.held[(size_t)expert] = layer.turn;
    wanted_.push_back(expert);
    if (layer.slot_of[(size_t)expert] < 0) {
      misses_.push_back(Miss{expert, -1});
    }
  }
  settle(ticket.layer);
  if (!place(ticket.layer, misses_, layer.turn)) {
    fail("one round needs more experts than the layer has slots");
    return false;
  }
  const size_t missed = misses_.size();
  order(ticket.layer, misses_, false);
  if (ticket.layer + 1 < spec_.layers) {
    order_ahead(ticket.layer + 1, box_ + (size_t)ticket.layer * kBoxInts + 4 * kMaxPicks, ticket.count);
  }
  const bool waited =
      spec_.awake ? arrive_listening(ticket.layer, wanted_) : arrive(ticket.layer, wanted_);
  answer(ticket);
  std::lock_guard stats_lock(stats_mutex_);
  stats_.turns += 1;
  stats_.picks += wanted_.size();
  stats_.misses += missed;
  stats_.late += waited;
  stats_.serve_ns += now_ns() - start;
  return waited;
}

// Writes the slot of every job and of every pick into the mailbox.
void ExpertBank::answer(const Ticket& ticket) {
  const Layer& layer = layers_[(size_t)ticket.layer];
  int32_t* ids = box_ + (size_t)ticket.layer * kBoxInts;
  int32_t* slots = ids + 2 * kMaxPicks;
  for (int i : {0, kMaxPicks}) {
    for (int end = i + ticket.count; i < end; ++i) {
      const int expert = ids[i];
      const int slot = expert < 0 || expert >= spec_.experts ? -1 : layer.slot_of[(size_t)expert];
      slots[i] = slot < 0 && expert >= 0 && ticket.rehearsed ? expert % layer.slots : slot;
    }
  }
  std::atomic_thread_fence(std::memory_order_seq_cst);
}

void ExpertBank::rehearse(bool on) {
  if (on) {  // its first and second run of a round must meet the same slots
    std::lock_guard lock(state_mutex_);
    for (int l = 0; l < spec_.layers; ++l) {
      arrive(l, layers_[(size_t)l].early);
    }
  }
  std::lock_guard lock(queue_mutex_);
  rehearsing_ = on;
}

// A layer's likely picks, from a turn of their own ahead of its real ones.
void ExpertBank::tell(const Ticket& ticket) {
  if (!ticket.rehearsed) {
    std::lock_guard lock(state_mutex_);
    order_ahead(ticket.layer - spec_.layers, box_ + (size_t)ticket.layer * kBoxInts + kMaxPicks, ticket.count);
  }
}

// Orders the experts a layer will most likely pick in its coming turn, behind
// everything the GPU waits for. They stay until it has had that turn; only its
// real picks count as use.
void ExpertBank::order_ahead(int index, const int32_t* guess, int count) {
  Layer& layer = layers_[(size_t)index];
  const uint32_t turn = layer.turn + 1;
  misses_.clear();
  // Every row's best first: the further down a row's list, the likelier the guess is wrong.
  for (int rank = 0; rank < spec_.named; ++rank) {
    for (int i = rank; i < count; i += spec_.row_picks) {
      const int expert = guess[i];
      if (expert < 0 || expert >= spec_.experts || layer.likely[(size_t)expert] == turn) {
        continue;
      }
      layer.likely[(size_t)expert] = turn;
      if (layer.slot_of[(size_t)expert] < 0) {
        misses_.push_back(Miss{expert, -1});
      }
    }
  }
  if (misses_.empty()) {
    return;
  }
  place(index, misses_, turn);
  for (const Miss& miss : misses_) {
    layer.early.push_back(miss.expert);
  }
  order(index, misses_, true);
  std::lock_guard stats_lock(stats_mutex_);
  stats_.early += misses_.size();
}

// What was ordered ahead for a layer, now that it has named its experts: those
// it picked move to the front, the others are dropped unless a reader has begun.
void ExpertBank::settle(int index) {
  Layer& layer = layers_[(size_t)index];
  if (layer.early.empty()) {
    return;
  }
  uint64_t right = 0;
  uint64_t dropped = 0;
  {
    std::lock_guard lock(pieces_mutex_);
    for (int32_t expert : layer.early) {
      const auto mine = [&](const Piece& piece) {
        return piece.layer == index && piece.expert == expert;
      };
      const auto first = std::stable_partition(
          early_.begin(), early_.end(), [&](const Piece& piece) { return !mine(piece); });
      if (layer.held[(size_t)expert] == layer.turn) {
        right += 1;
        urgent_.insert(urgent_.end(), first, early_.end());
      } else if (first != early_.end() && early_.end() - first == first->of) {
        dropped += 1;
        left(index, expert).store(0, std::memory_order_release);
        layer.expert_in[(size_t)layer.slot_of[(size_t)expert]] = -1;
        layer.slot_of[(size_t)expert] = -1;
      } else {
        continue;  // somebody is reading it: the rest follows at its own pace
      }
      early_.erase(first, early_.end());
    }
  }
  layer.early.clear();
  std::lock_guard stats_lock(stats_mutex_);
  stats_.early_right += right;
  stats_.early_dropped += dropped;
}

// The last place at or before `limit` where an expert's bytes may be cut in two.
uint64_t ExpertBank::cut(uint64_t limit) const {
  size_t p = 0;
  while (limit > part_at_[p + 1]) {
    ++p;
  }
  return limit == part_at_[p + 1] ? limit
                                  : part_at_[p] + (limit - part_at_[p]) / unit_[p] * unit_[p];
}

void ExpertBank::store(size_t part, const uint8_t* from, uint8_t* to, uint64_t bytes) const {
  if (spec_.outputs == 0 || part == 1) {
    std::memcpy(to, from, bytes);
  } else if (part == 0) {
    expert_weight_codes(from, to, bytes);
  } else if (part == 2) {
    expert_weight_columns(from, to, bytes / unit_[2] * 256, (size_t)spec_.channels);
  } else {
    expert_scale_columns(from, to, bytes / unit_[3] * 256, (size_t)spec_.channels / 32);
  }
}

// Puts experts on the readers' list. Their slots are taken from here on.
void ExpertBank::order(int index, const std::vector<Miss>& misses, bool early, bool staged) {
  if (misses.empty()) {
    return;
  }
  const size_t parts = spec_.part_bytes.size();
  std::vector<Piece> pieces;
  pieces.reserve(misses.size() * 7);
  for (const Miss& miss : misses) {
    const size_t row = ((size_t)index * (size_t)spec_.experts + (size_t)miss.expert) * parts;
    const size_t begin = pieces.size();
    for (size_t p = 0; p < parts;) {
      // Parts that follow each other in the file are one run.
      size_t end = p + 1;
      while (end < parts && spec_.file_of[row + end] == spec_.file_of[row + p] &&
             (uint64_t)spec_.offset_of[row + end] ==
                 (uint64_t)spec_.offset_of[row + p] + (part_at_[end] - part_at_[p])) {
        ++end;
      }
      for (uint64_t at = part_at_[p]; at < part_at_[end];) {
        const uint64_t to = cut(std::min(at + kReadBytes, part_at_[end]));
        pieces.push_back(Piece{
            index, miss.expert, staged ? spec_.layers : index, miss.slot, 0,
            fds_[(size_t)spec_.file_of[row + p]],
            (uint64_t)spec_.offset_of[row + p] + (at - part_at_[p]), at, to - at});
        at = to;
      }
      p = end;
    }
    for (size_t i = begin; i < pieces.size(); ++i) {
      pieces[i].of = (int)(pieces.size() - begin);
    }
    left(index, miss.expert).store((int32_t)(pieces.size() - begin), std::memory_order_release);
  }
  {
    std::lock_guard lock(pieces_mutex_);
    std::deque<Piece>& list = early ? early_ : urgent_;
    list.insert(list.end(), pieces.begin(), pieces.end());
  }
  pieces_cv_.notify_all();
  std::lock_guard stats_lock(stats_mutex_);
  stats_.bytes += misses.size() * part_at_.back();
}

bool ExpertBank::here(int index, const std::vector<int32_t>& experts) {
  for (int32_t expert : experts) {
    if (left(index, expert).load(std::memory_order_acquire) > 0) {
      return stop_.load();
    }
  }
  return true;
}

// Waits until all of `experts` are in their slots; true when it had to.
bool ExpertBank::arrive(int index, const std::vector<int32_t>& experts) {
  if (here(index, experts)) {
    return false;
  }
  std::unique_lock lock(pieces_mutex_);
  arrived_cv_.wait(lock, [&] { return here(index, experts); });
  return true;
}

// The same for the service, which stays awake: while a layer's experts are on
// their way the GPU names the next layer's, and their reads can start.
bool ExpertBank::arrive_listening(int index, const std::vector<int32_t>& experts) {
  bool waited = false;
  for (; !here(index, experts); waited = true) {
    Ticket guess;
    {
      std::lock_guard lock(queue_mutex_);
      if (queue_.size() > 1 && queue_[1].layer >= spec_.layers && queue_[1].value > told_) {
        guess = queue_[1];
      }
    }
    if (guess.value > 0 && asked_.signaledValue >= guess.value) {
      told_ = guess.value;
      if (!guess.rehearsed) {
        order_ahead(guess.layer - spec_.layers,
                    box_ + (size_t)guess.layer * kBoxInts + kMaxPicks, guess.count);
      }
    }
    __asm__ volatile("isb sy");
  }
  return waited;
}

void ExpertBank::read_pieces() {
  ::pthread_setname_np("mtplx-expert-io");
  ::pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
  if (spec_.awake) {
    real_time();
  }
  while (true) {
    Piece piece;
    {
      std::unique_lock lock(pieces_mutex_);
      pieces_cv_.wait(lock, [&] { return stop_.load() || !urgent_.empty() || !early_.empty(); });
      if (stop_.load()) {
        return;
      }
      std::deque<Piece>& list = urgent_.empty() ? early_ : urgent_;
      piece = list.front();
      list.pop_front();
    }
    read_piece(piece);
    if (left(piece.layer, piece.expert).fetch_sub(1, std::memory_order_acq_rel) == 1) {
      std::lock_guard lock(pieces_mutex_);
      arrived_cv_.notify_all();
    }
  }
}

void ExpertBank::read_piece(const Piece& piece) {
  // Whole blocks, so the SSD can write straight into the buffer.
  const uint64_t from = piece.file_at / kBlock * kBlock;
  const uint64_t to = piece.file_at + piece.bytes;
  const uint64_t want = (to - from + kBlock - 1) / kBlock * kBlock;
  uint8_t* block = scratch();
  std::string why = "no memory to read into";
  // The last block of a file is short: ask for no more than the piece needs there.
  if (block == nullptr ||
      (!read_all(piece.fd, block, want, from, &why) &&
       !read_all(piece.fd, block, to - from, from, &why))) {
    fail(why);
    return;
  }
  const uint8_t* bytes = block + (piece.file_at - from);
  const Layer& layer = layers_[(size_t)piece.into];
  uint64_t at = piece.at;
  uint64_t rest = piece.bytes;
  for (size_t p = 0; p < spec_.part_bytes.size() && rest > 0; ++p) {
    if (at >= part_at_[p + 1]) {
      continue;
    }
    const uint64_t here = std::min(rest, part_at_[p + 1] - at);
    store(p, bytes,
          layer.parts[p] + (uint64_t)piece.slot * stride_[p] + (at - part_at_[p]), here);
    bytes += here;
    at += here;
    rest -= here;
  }
}

// Lets the turns the GPU has already raised be answered first.
void ExpertBank::turns_first() {
  std::unique_lock lock(queue_mutex_);
  queue_cv_.wait(lock, [&] {
    return stop_.load() || queue_.empty() || queue_.front().value > asked_.signaledValue;
  });
}

std::vector<int32_t> ExpertBank::load(
    int layer_index,
    const std::vector<int32_t>& wanted,
    const std::vector<float>& weight,
    const std::vector<int32_t>& busy) {
  turns_first();
  std::lock_guard lock(state_mutex_);
  Layer& layer = layers_[(size_t)layer_index];
  next_turn(layer, 0);
  for (int32_t expert : busy) {
    layer.held[(size_t)expert] = layer.turn;
  }
  std::vector<Miss> misses;
  for (size_t i = 0; i < wanted.size(); ++i) {
    layer.held[(size_t)wanted[i]] = layer.turn;
    if (i < weight.size()) {
      layer.score[(size_t)wanted[i]] += weight[i] * layer.unit;
    }
    if (layer.slot_of[(size_t)wanted[i]] < 0) {
      misses.push_back(Miss{wanted[i], -1});
    }
  }
  settle(layer_index);
  if (!place(layer_index, misses, layer.turn)) {
    throw std::runtime_error("One pass needs more experts than the layer has slots");
  }
  const uint64_t from = now_ns();
  order(layer_index, misses, false);
  arrive(layer_index, wanted);
  std::vector<int32_t> out;
  out.reserve(wanted.size());
  for (int32_t expert : wanted) {
    out.push_back(layer.slot_of[(size_t)expert]);
  }
  std::lock_guard stats_lock(stats_mutex_);
  stats_.bulk_misses += misses.size();
  stats_.bulk_waited_ns += now_ns() - from;
  return out;
}

std::vector<int32_t> ExpertBank::resident(int layer) {
  std::lock_guard lock(state_mutex_);
  return layers_[(size_t)layer].slot_of;
}

std::vector<double> ExpertBank::note(
    int layer_index,
    const std::vector<int32_t>& experts,
    const std::vector<float>& weight,
    int turns) {
  turns_first();
  std::lock_guard lock(state_mutex_);
  Layer& layer = layers_[(size_t)layer_index];
  next_turn(layer, turns);
  for (size_t i = 0; i < experts.size() && i < weight.size(); ++i) {
    layer.score[(size_t)experts[i]] += weight[i] * layer.unit;
    layer.held[(size_t)experts[i]] = layer.turn;
  }
  settle(layer_index);
  std::vector<int32_t> loading;
  for (int32_t expert : layer.expert_in) {
    if (expert >= 0 && left(layer_index, expert).load(std::memory_order_acquire) > 0) {
      loading.push_back(expert);
    }
  }
  arrive(layer_index, loading);
  return layer.score;  // in units of layer.unit: only their order matters
}

void ExpertBank::fetch(
    int layer_index,
    const std::vector<int32_t>& experts,
    const std::vector<int32_t>& to,
    bool staged) {
  std::vector<Miss> misses;
  std::lock_guard lock(state_mutex_);
  Layer& layer = layers_[(size_t)layer_index];
  for (size_t i = 0; i < experts.size(); ++i) {
    misses.push_back(Miss{experts[i], to.at(i)});
    if (!staged) {
      int32_t& in = layer.expert_in.at((size_t)to[i]);
      if (in >= 0) {
        layer.slot_of[(size_t)in] = -1;
      }
      in = experts[i];
      layer.slot_of.at((size_t)experts[i]) = to[i];
    }
  }
  order(layer_index, misses, false, staged);
  std::lock_guard stats_lock(stats_mutex_);
  stats_.bulk_misses += misses.size();
}

void ExpertBank::await(int layer_index, const std::vector<int32_t>& experts) {
  const uint64_t from = now_ns();
  arrive(layer_index, experts);
  std::lock_guard stats_lock(stats_mutex_);
  stats_.bulk_waited_ns += now_ns() - from;
}

ExpertStats ExpertBank::stats() const {
  std::lock_guard lock(stats_mutex_);
  return stats_;
}

std::string ExpertBank::error() const {
  if (!failed_.load(std::memory_order_acquire)) {
    return "";
  }
  std::lock_guard lock(stats_mutex_);
  return error_;
}

void ExpertBank::fail(const std::string& why) {
  std::lock_guard lock(stats_mutex_);
  if (error_.empty()) {
    error_ = "An expert could not be read from the SSD: " + why;
  }
  failed_.store(true, std::memory_order_release);
}

}  // namespace mtplx_engine
