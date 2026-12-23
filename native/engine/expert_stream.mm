// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0

#import "expert_stream.h"

#include "io_pool.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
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

// Six reads of one expert keep the SSD's queue full for a single miss.
constexpr uint64_t kReadBytes = 34 * 16384;
constexpr uint64_t kBlock = 4096;
constexpr size_t kReaders = 16;

uint64_t now_ns() {
  return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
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

constexpr auto kCopySource = R"(
    #include <metal_stdlib>
    using namespace metal;
    kernel void KERNEL(device const int* from [[buffer(0)]], device int* to [[buffer(1)]],
                       uint i [[thread_position_in_grid]]) { to[i] = from[i]; }
)";

MTL::ComputePipelineState* copy_kernel(mx::Stream stream, const char* name) {
  auto& device = mx::metal::device(stream.device);
  const std::string kernel(name);
  auto* library = device.get_library(kernel, [&kernel] {
    std::string source(kCopySource);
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
        inputs[1], {1}, flags, (size_t)count, (int64_t)layer_ * 2 * ExpertBank::kMaxPicks);
    auto& encoder = mx::metal::get_command_encoder(stream());
    encoder.set_compute_pipeline_state(copy_kernel(stream(), kExpertAskKernel));
    encoder.set_input_array(inputs[0], 0);
    encoder.set_output_array(out, 1);
    for (size_t i = 2; i < inputs.size(); ++i) {
      if (!inputs[i].is_available()) {
        encoder.set_input_array(inputs[i], 2);  // the kernel has no such argument: only the order counts
      }
    }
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
    return {inputs[0].shape()};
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
    encoder.set_compute_pipeline_state(copy_kernel(stream(), kExpertTakeKernel));
    encoder.set_input_array(inputs[0], 0, (int64_t)ExpertBank::kMaxPicks * sizeof(int32_t));
    encoder.set_output_array(out, 1);
    encoder.dispatch_threads(MTL::Size(count, 1, 1), MTL::Size(std::min(count, 32), 1, 1));
  }

 private:
  std::shared_ptr<ExpertBank> bank_;
  int layer_;
};

}  // namespace

mx::array expert_ask(
    const std::shared_ptr<ExpertBank>& bank,
    int layer,
    const mx::array& ids,
    const std::vector<mx::array>& after) {
  if (ids.size() < 1 || ids.size() > ExpertBank::kMaxPicks || ids.ndim() != 1 || ids.itemsize() != 4) {
    throw std::invalid_argument("Expected up to 320 expert ids in one row of 32-bit integers");
  }
  auto stream = mx::default_stream(mx::default_device());
  std::vector<mx::array> inputs{mx::contiguous(ids, false, stream), bank->mailbox()};
  inputs.insert(inputs.end(), after.begin(), after.end());
  return mx::array(
      ids.shape(), mx::int32, std::make_shared<ExpertAsk>(stream, bank, layer), std::move(inputs));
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
      asked.shape(), mx::int32, std::make_shared<ExpertTake>(stream, bank, layer), std::move(inputs));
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
      mailbox_(mx::full({spec_.layers, 2, kMaxPicks}, -1, mx::int32)) {
  const size_t parts = spec_.part_bytes.size();
  const size_t entries = (size_t)spec_.layers * (size_t)spec_.experts * parts;
  if (parts == 0 || spec_.layers < 1 || arrays_.size() != (size_t)spec_.layers * parts ||
      spec_.file_of.size() != entries || spec_.offset_of.size() != entries) {
    throw std::invalid_argument("The expert table does not match the slots");
  }
  uint64_t at = 0;
  for (uint64_t bytes : spec_.part_bytes) {
    part_at_.push_back(at);
    at += bytes;
  }
  part_at_.push_back(at);
  mx::eval(mailbox_);
  box_ = mailbox_.data<int32_t>();
  layers_.resize((size_t)spec_.layers);
  for (int l = 0; l < spec_.layers; ++l) {
    Layer& layer = layers_[(size_t)l];
    for (size_t p = 0; p < parts; ++p) {
      mx::array& array = arrays_[(size_t)l * parts + p];
      if (p == 0) {
        layer.slots = array.shape(0);
      }
      if (array.shape(0) != layer.slots || !array.flags().row_contiguous ||
          array.nbytes() != (size_t)layer.slots * spec_.part_bytes[p]) {
        throw std::invalid_argument("An expert slot array has the wrong size");
      }
      layer.parts.push_back(array.data<uint8_t>());
    }
    layer.slot_of.assign((size_t)spec_.experts, -1);
    layer.expert_in.assign((size_t)layer.slots, -1);
    layer.score.assign((size_t)spec_.experts, 0.0);
    layer.held.assign((size_t)spec_.experts, 0);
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
  if (service_.joinable()) {
    service_.join();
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
  return (int)(offset / (2 * kMaxPicks * sizeof(int32_t)));
}

int ExpertBank::layer_of_take(uint64_t offset) {
  return layer_of_ask(offset - kMaxPicks * sizeof(int32_t));
}

void ExpertBank::encode_ask(id<MTLCommandBuffer> buffer, int layer, int count) {
  uint64_t value = 0;
  {
    std::lock_guard lock(queue_mutex_);
    value = ++next_value_;
    layers_[(size_t)layer].last_ticket = value;
    queue_.push_back(Ticket{value, layer, count});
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
      [asked_ waitUntilSignaledValue:ticket.value timeoutMS:100];
    }
    serve(ticket);
    ready_.signaledValue = ticket.value;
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

// The free slot, or the one whose expert has the lowest score. An expert this
// turn needs is never chosen.
int ExpertBank::evict(Layer& layer) {
  int best = -1;
  double lowest = 0.0;
  for (int s = 0; s < layer.slots; ++s) {
    const int expert = layer.expert_in[(size_t)s];
    if (expert < 0) {
      return s;
    }
    if (layer.held[(size_t)expert] == layer.turn) {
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

void ExpertBank::serve(const Ticket& ticket) {
  const uint64_t start = now_ns();
  std::lock_guard lock(state_mutex_);
  Layer& layer = layers_[(size_t)ticket.layer];
  const int32_t* picks = box_ + (size_t)ticket.layer * 2 * kMaxPicks;
  int32_t* answer = box_ + (size_t)ticket.layer * 2 * kMaxPicks + kMaxPicks;
  next_turn(layer, 1);
  misses_.clear();
  uint64_t distinct = 0;
  for (int i = 0; i < ticket.count; ++i) {
    const int expert = picks[i];
    if (expert < 0 || expert >= spec_.experts || layer.held[(size_t)expert] == layer.turn) {
      continue;
    }
    distinct += 1;
    layer.score[(size_t)expert] += layer.unit;
    layer.held[(size_t)expert] = layer.turn;
    if (layer.slot_of[(size_t)expert] < 0) {
      misses_.push_back(Miss{expert, -1});
    }
  }
  for (Miss& miss : misses_) {
    miss.slot = evict(layer);
    if (miss.slot < 0) {
      fail("one round needs more experts than the layer has slots");
      return;
    }
    layer.expert_in[(size_t)miss.slot] = miss.expert;
    layer.slot_of[(size_t)miss.expert] = miss.slot;
  }
  uint64_t reading = 0;
  if (!misses_.empty()) {
    const uint64_t from = now_ns();
    read(layer, ticket.layer, misses_);
    reading = now_ns() - from;
  }
  for (int i = 0; i < ticket.count; ++i) {
    const int expert = picks[i];
    answer[i] = expert < 0 || expert >= spec_.experts ? -1 : layer.slot_of[(size_t)expert];
  }
  std::atomic_thread_fence(std::memory_order_seq_cst);
  std::lock_guard stats_lock(stats_mutex_);
  stats_.turns += 1;
  stats_.picks += distinct;
  stats_.misses += misses_.size();
  stats_.bytes += misses_.size() * part_at_.back();
  stats_.late += misses_.empty() ? 0 : 1;
  stats_.serve_ns += now_ns() - start;
  stats_.read_ns += reading;
}

void ExpertBank::read(const Layer& layer, int layer_index, const std::vector<Miss>& misses) {
  struct Piece {
    int fd;
    int slot;
    uint64_t file_at;
    uint64_t expert_at;  // in the expert's own bytes, parts one after another
    uint64_t bytes;
  };
  const size_t parts = spec_.part_bytes.size();
  std::vector<Piece> pieces;
  pieces.reserve(misses.size() * 7);
  for (const Miss& miss : misses) {
    const size_t row =
        ((size_t)layer_index * (size_t)spec_.experts + (size_t)miss.expert) * parts;
    for (size_t p = 0; p < parts;) {
      // Parts that follow each other in the file are one run.
      size_t end = p + 1;
      while (end < parts && spec_.file_of[row + end] == spec_.file_of[row + p] &&
             (uint64_t)spec_.offset_of[row + end] ==
                 (uint64_t)spec_.offset_of[row + p] + (part_at_[end] - part_at_[p])) {
        ++end;
      }
      const uint64_t run = part_at_[end] - part_at_[p];
      for (uint64_t at = 0; at < run; at += kReadBytes) {
        pieces.push_back(Piece{
            fds_[(size_t)spec_.file_of[row + p]], miss.slot,
            (uint64_t)spec_.offset_of[row + p] + at, part_at_[p] + at,
            std::min(kReadBytes, run - at)});
      }
      p = end;
    }
  }
  auto place = [&](const Piece& piece, const uint8_t* from) {
    uint64_t at = piece.expert_at;
    uint64_t left = piece.bytes;
    for (size_t p = 0; p < parts && left > 0; ++p) {
      if (at >= part_at_[p + 1]) {
        continue;
      }
      const uint64_t here = std::min(left, part_at_[p + 1] - at);
      std::memcpy(
          layer.parts[p] + (uint64_t)piece.slot * spec_.part_bytes[p] + (at - part_at_[p]),
          from, here);
      from += here;
      at += here;
      left -= here;
    }
  };
  IoPool::instance().parallel_for(pieces.size(), kReaders, [&](size_t index) noexcept {
    const Piece& piece = pieces[index];
    // Whole blocks, so the SSD can write straight into the buffer.
    const uint64_t from = piece.file_at / kBlock * kBlock;
    const uint64_t to = piece.file_at + piece.bytes;
    uint8_t* block = scratch();
    std::string why = "no memory to read into";
    const uint64_t skip = piece.file_at - from;
    uint64_t want = (to - from + kBlock - 1) / kBlock * kBlock;
    if (block == nullptr) {
      fail(why);
      return;
    }
    // The last block of a file is short: ask for no more than the piece needs there.
    if (!read_all(piece.fd, block, want, from, &why) &&
        !read_all(piece.fd, block, to - from, from, &why)) {
      fail(why);
      return;
    }
    place(piece, block + skip);
  });
}

std::vector<int32_t> ExpertBank::load(
    int layer_index,
    const std::vector<int32_t>& wanted,
    const std::vector<float>& weight,
    const std::vector<int32_t>& busy) {
  {
    // Let the turns the GPU has already raised be answered first.
    std::unique_lock lock(queue_mutex_);
    queue_cv_.wait(lock, [&] {
      return stop_.load() || queue_.empty() || queue_.front().value > asked_.signaledValue;
    });
  }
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
  for (Miss& miss : misses) {
    miss.slot = evict(layer);
    if (miss.slot < 0) {
      throw std::runtime_error("One pass needs more experts than the layer has slots");
    }
    layer.expert_in[(size_t)miss.slot] = miss.expert;
    layer.slot_of[(size_t)miss.expert] = miss.slot;
  }
  const uint64_t from = now_ns();
  if (!misses.empty()) {
    read(layer, layer_index, misses);
  }
  std::vector<int32_t> out;
  out.reserve(wanted.size());
  for (int32_t expert : wanted) {
    out.push_back(layer.slot_of[(size_t)expert]);
  }
  std::lock_guard stats_lock(stats_mutex_);
  stats_.bulk_misses += misses.size();
  stats_.bulk_read_ns += now_ns() - from;
  stats_.bytes += misses.size() * part_at_.back();
  return out;
}

std::vector<int32_t> ExpertBank::resident(int layer) {
  std::lock_guard lock(state_mutex_);
  return layers_[(size_t)layer].slot_of;
}

void ExpertBank::note(
    int layer_index,
    const std::vector<int32_t>& experts,
    const std::vector<float>& weight,
    int turns) {
  std::lock_guard lock(state_mutex_);
  Layer& layer = layers_[(size_t)layer_index];
  next_turn(layer, turns);
  for (size_t i = 0; i < experts.size() && i < weight.size(); ++i) {
    layer.score[(size_t)experts[i]] += weight[i] * layer.unit;
  }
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
