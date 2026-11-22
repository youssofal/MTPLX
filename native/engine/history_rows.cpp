#include "history_rows.h"

#include <algorithm>
#include <stdexcept>
#include "mlx/allocator.h"
#include "mlx/backend/metal/device.h"
#include "mlx/primitives.h"
#include "mlx/utils.h"

namespace mtplx_engine {
namespace mx = mlx::core;
namespace {

constexpr auto kName = "custom_kernel_mtplx_write_history_rows";
constexpr auto kSource = R"(
    #include <metal_stdlib>
    using namespace metal;
    kernel void custom_kernel_mtplx_write_history_rows(
        device const ushort* history [[buffer(0)]], device const ushort* patch [[buffer(1)]],
        device const int* offset [[buffer(2)]], device ushort* out [[buffer(3)]],
        constant uint4& shape [[buffer(4)]], constant uint& workers [[buffer(5)]],
        constant ulong* patch_stride [[buffer(6)]], constant ulong* history_stride [[buffer(7)]],
        constant uint& aligned_history [[buffer(8)]], uint3 index [[thread_position_in_grid]]) {
        const uint head = index.z % shape.x, batch = index.z / shape.x;
        const uint feature = index.x * 4;
        const ulong bank_base = ulong(index.z) * shape.y * shape.w + feature;
        const long start = offset[0];
        const bool valid = start >= 0 && start + shape.z <= shape.y;
        if (index.y < shape.z && valid) {
            const ulong src = batch*patch_stride[0] + head*patch_stride[1] +
                              index.y*patch_stride[2] + feature*patch_stride[3];
            const ushort4 incoming(patch[src], patch[src+patch_stride[3]],
                                   patch[src+2*patch_stride[3]], patch[src+3*patch_stride[3]]);
            const ulong dst = bank_base + (ulong(start) + index.y)*shape.w;
            *reinterpret_cast<device ushort4*>(out + dst) = incoming;
        }
        // A sole owner donated its storage. A retained history needs its
        // unchanged rows in the new buffer. Both use exactly the same grid.
        if (history == out) return;
        for (ulong row = index.y; row < shape.y; row += workers) {
            if (valid && row >= ulong(start) && row < ulong(start) + shape.z) continue;
            const ulong src = batch*history_stride[0] + head*history_stride[1] +
                              row*history_stride[2] + feature*history_stride[3];
            const ushort4 old = aligned_history ? *reinterpret_cast<const device ushort4*>(history + src) :
                ushort4(history[src], history[src+history_stride[3]],
                        history[src+2*history_stride[3]], history[src+3*history_stride[3]]);
            *reinterpret_cast<device ushort4*>(out + bank_base + row*shape.w) = old;
        }
    })";

class WriteHistoryRows final : public mx::UnaryPrimitive {
 public:
  using UnaryPrimitive::UnaryPrimitive;
  const char* name() const override { return kName; }
  bool is_equivalent(const mx::Primitive&) const override { return true; }
  std::vector<mx::Shape> output_shapes(const std::vector<mx::array>& inputs) override {
    return {inputs[0].shape()};
  }
  void eval_cpu(const std::vector<mx::array>&, mx::array&) override {
    throw std::invalid_argument("write_history_rows requires a Metal stream");
  }
  void eval_gpu(const std::vector<mx::array>& inputs, mx::array& out) override {
    const auto& history = inputs[0];
    const auto& rows = inputs[1];
    const uint32_t aligned = history.flags().row_contiguous && history.offset() % 8 == 0;
    if (aligned && history.is_donatable()) {
      out.copy_shared_buffer(history);
    } else {
      out.set_data(mx::allocator::malloc(out.nbytes()));
    }
    auto& device = mx::metal::device(stream().device);
    auto* library = device.get_library(kName, [] { return std::string(kSource); });
    auto* kernel = device.get_kernel(kName, library);
    auto& encoder = mx::metal::get_command_encoder(stream());
    encoder.set_compute_pipeline_state(kernel);
    encoder.set_input_array(history, 0);
    encoder.set_input_array(rows, 1);
    encoder.set_input_array(inputs[2], 2);
    encoder.set_output_array(out, 3);
    const uint32_t shape[] = {uint32_t(history.shape(1)), uint32_t(history.shape(2)),
                              uint32_t(rows.shape(2)), uint32_t(history.shape(3))};
    const uint32_t workers = std::min(shape[1], std::max(shape[2], 256u));
    encoder.set_bytes(shape, 4);
    encoder.set_bytes(workers, 5);
    encoder.set_vector_bytes(rows.strides(), 6);
    encoder.set_vector_bytes(history.strides(), 7);
    encoder.set_bytes(aligned, 8);
    MTL::Size grid(shape[3] / 4, workers, size_t(history.shape(0)) * shape[0]);
    encoder.dispatch_threads(grid, MTL::Size(std::min(grid.width, kernel->maxTotalThreadsPerThreadgroup()), 1, 1));
  }
};

// Several streams' kept rows of one visit in one launch (the shared round's commit): stream s's
// rows come from the shared panel at [start, start + count) and land at its history's rows offset + i
// (modulo ring for a window ring). Each history is written in place when it is the sole owner of its
// storage, as write_history_rows does; otherwise its unchanged rows are copied into a new buffer in
// the same launch. Both paths write the same bytes as one write_history_rows a stream.
constexpr auto kManyName = "custom_kernel_mtplx_write_history_rows_many";
constexpr auto kManySource = R"(
    #include <metal_stdlib>
    using namespace metal;
    // offset, start, count, ring, rows (the bank's rows), donated; the history's element strides
    struct Stream { uint offset, start, count, ring, rows, donated; ulong stride[4]; };
    kernel void custom_kernel_mtplx_write_history_rows_many(
        device const ushort* panel [[buffer(0)]], constant Stream* streams [[buffer(1)]],
        constant uint4& shape [[buffer(2)]], constant ulong* panel_stride [[buffer(3)]],
        device ushort* o0 [[buffer(4)]], device ushort* o1 [[buffer(5)]], device ushort* o2 [[buffer(6)]],
        device ushort* o3 [[buffer(7)]], device ushort* o4 [[buffer(8)]], device ushort* o5 [[buffer(9)]],
        device ushort* o6 [[buffer(10)]], device ushort* o7 [[buffer(11)]],
        device const ushort* h0 [[buffer(12)]], device const ushort* h1 [[buffer(13)]],
        device const ushort* h2 [[buffer(14)]], device const ushort* h3 [[buffer(15)]],
        device const ushort* h4 [[buffer(16)]], device const ushort* h5 [[buffer(17)]],
        device const ushort* h6 [[buffer(18)]], device const ushort* h7 [[buffer(19)]],
        uint3 index [[thread_position_in_grid]]) {
        // shape: heads, dim, streams, workers
        const uint s = index.z / shape.x, head = index.z % shape.x;
        if (s >= shape.z) return;
        constant Stream& st = streams[s];
        device ushort* out = s == 0 ? o0 : s == 1 ? o1 : s == 2 ? o2 : s == 3 ? o3 :
                             s == 4 ? o4 : s == 5 ? o5 : s == 6 ? o6 : o7;
        device const ushort* hist = s == 0 ? h0 : s == 1 ? h1 : s == 2 ? h2 : s == 3 ? h3 :
                                    s == 4 ? h4 : s == 5 ? h5 : s == 6 ? h6 : h7;
        const uint feature = index.x * 4;
        // The output is row-contiguous: a donated history is (only aligned row-contiguous ones are
        // donated), a new buffer is by construction.
        const ulong base = ulong(head) * st.rows * shape.y + feature;
        if (index.y < st.count) {
            const ulong src = head * panel_stride[1] + ulong(st.start + index.y) * panel_stride[2] +
                              feature * panel_stride[3];
            const ushort4 incoming(panel[src], panel[src + panel_stride[3]], panel[src + 2 * panel_stride[3]],
                                   panel[src + 3 * panel_stride[3]]);
            const uint row = st.ring ? (st.offset + index.y) % st.ring : st.offset + index.y;
            *reinterpret_cast<device ushort4*>(out + base + ulong(row) * shape.y) = incoming;
        }
        if (st.donated) return;
        // A retained history: its unchanged rows into the new buffer, read through its strides.
        for (uint row = index.y; row < st.rows; row += shape.w) {
            const uint rel = st.ring ? (row + st.ring - st.offset % st.ring) % st.ring : row - st.offset;
            if ((st.ring || row >= st.offset) && rel < st.count) continue;
            const ulong src = head * st.stride[1] + ulong(row) * st.stride[2] + feature * st.stride[3];
            const ushort4 old(hist[src], hist[src + st.stride[3]], hist[src + 2 * st.stride[3]],
                              hist[src + 3 * st.stride[3]]);
            *reinterpret_cast<device ushort4*>(out + base + ulong(row) * shape.y) = old;
        }
    })";

struct ManyStream {
  uint32_t offset, start, count, ring, rows, donated;
  uint64_t stride[4];
};
static_assert(sizeof(ManyStream) == 56, "the kernel's Stream layout");

class WriteHistoryRowsMany final : public mx::Primitive {
 public:
  WriteHistoryRowsMany(mx::Stream stream, std::vector<std::array<uint32_t, 4>> plan)
      : mx::Primitive(stream), plan_(std::move(plan)) {}
  const char* name() const override { return kManyName; }
  bool is_equivalent(const mx::Primitive& other) const override {
    return plan_ == static_cast<const WriteHistoryRowsMany&>(other).plan_;
  }
  std::vector<mx::Shape> output_shapes(const std::vector<mx::array>& inputs) override {
    std::vector<mx::Shape> out;
    for (size_t i = 1; i < inputs.size(); ++i) out.push_back(inputs[i].shape());
    return out;
  }
  void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::invalid_argument("write_history_rows_many requires a Metal stream");
  }
  void eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
    // make_arrays gives every output its own copy of the inputs, so a history nothing else holds
    // still counts one owner a sibling and is_donatable() never holds. Drop the other siblings'
    // copies now (the array being evaluated keeps its own, which the graph's bookkeeping reads
    // after this call; MLX clears them all when it detaches the outputs anyway): a history is then
    // written in place exactly when write_history_rows would write it in place.
    for (auto& out : outputs) {
      if (&out.inputs() != &inputs) out.inputs().clear();
    }
    const auto& panel = inputs[0];
    const size_t n = outputs.size();
    std::vector<ManyStream> streams(n);
    uint32_t workers = 1;
    for (size_t s = 0; s < n; ++s) {
      const auto& history = inputs[1 + s];
      auto& out = outputs[s];
      const bool donated =
          history.flags().row_contiguous && history.offset() % 8 == 0 && history.is_donatable();
      if (donated) {
        out.copy_shared_buffer(history);
      } else {
        out.set_data(mx::allocator::malloc(out.nbytes()));
      }
      const auto& p = plan_[s];
      const auto& hs = history.strides();
      streams[s] = {p[0], p[1], p[2], p[3], uint32_t(history.shape(2)), donated ? 1u : 0u,
                    {uint64_t(hs[0]), uint64_t(hs[1]), uint64_t(hs[2]), uint64_t(hs[3])}};
      workers = std::max(workers, p[2]);
      if (!donated) workers = std::max(workers, std::min(uint32_t(history.shape(2)), 256u));
    }
    auto& device = mx::metal::device(stream().device);
    auto* library = device.get_library(kManyName, [] { return std::string(kManySource); });
    auto* kernel = device.get_kernel(kManyName, library);
    auto& encoder = mx::metal::get_command_encoder(stream());
    encoder.set_compute_pipeline_state(kernel);
    encoder.set_input_array(panel, 0);
    encoder.set_bytes(streams.data(), int(streams.size()), 1);
    const uint32_t heads = uint32_t(inputs[1].shape(1)), dim = uint32_t(inputs[1].shape(3));
    const uint32_t shape[] = {heads, dim, uint32_t(n), workers};
    encoder.set_bytes(shape, 2);
    encoder.set_vector_bytes(panel.strides(), 3);
    for (size_t s = 0; s < kMaxManyStreams; ++s) {
      encoder.set_output_array(outputs[s < n ? s : 0], 4 + int(s));
    }
    for (size_t s = 0; s < kMaxManyStreams; ++s) {
      encoder.set_input_array(inputs[1 + (s < n ? s : 0)], 12 + int(s));
    }
    MTL::Size grid(dim / 4, workers, size_t(n) * heads);
    encoder.dispatch_threads(grid, MTL::Size(std::min(grid.width, kernel->maxTotalThreadsPerThreadgroup()), 1, 1));
  }

 private:
  std::vector<std::array<uint32_t, 4>> plan_;
};
} // namespace

mx::array write_history_rows(const mx::array& history, const mx::array& rows, const mx::array& offset) {
  if (history.ndim() != 4 || rows.ndim() != 4 || history.shape(0) != rows.shape(0) ||
      history.shape(1) != rows.shape(1) || history.shape(3) != rows.shape(3) || history.shape(3) % 4 ||
      !rows.size() || history.shape(2) < rows.shape(2) || history.dtype() != rows.dtype() ||
      (history.dtype() != mx::float16 && history.dtype() != mx::bfloat16) ||
      offset.dtype() != mx::int32 || offset.size() != 1 || offset.ndim() > 1) {
    throw std::invalid_argument("incompatible history, incoming rows or offset");
  }
  return mx::array(history.shape(), history.dtype(), std::make_shared<WriteHistoryRows>(mx::to_stream({})),
                   {history, rows, offset});
}

std::vector<mx::array> write_history_rows_many(
    const std::vector<mx::array>& histories, const mx::array& panel,
    const std::vector<std::array<uint32_t, 4>>& plan) {
  const size_t n = histories.size();
  if (!n || n > kMaxManyStreams || plan.size() != n || panel.ndim() != 4 || panel.shape(0) != 1 ||
      (panel.dtype() != mx::float16 && panel.dtype() != mx::bfloat16) || panel.shape(3) % 4) {
    throw std::invalid_argument("write_history_rows_many: 1 to 8 histories, one plan each, a (1, heads, R, dim) panel");
  }
  for (size_t s = 0; s < n; ++s) {
    const auto& h = histories[s];
    const auto& p = plan[s];
    if (h.ndim() != 4 || h.shape(0) != 1 || h.shape(1) != panel.shape(1) || h.shape(3) != panel.shape(3) ||
        h.dtype() != panel.dtype() || !p[2] ||
        uint64_t(p[1]) + p[2] > uint64_t(panel.shape(2)) ||
        (p[3] ? (p[3] != uint32_t(h.shape(2)) || p[2] > p[3] || p[0] >= p[3])
              : uint64_t(p[0]) + p[2] > uint64_t(h.shape(2)))) {
      throw std::invalid_argument("write_history_rows_many: a history or plan that does not fit");
    }
  }
  std::vector<mx::Shape> shapes;
  std::vector<mx::Dtype> dtypes;
  std::vector<mx::array> inputs{panel};
  for (const auto& h : histories) {
    shapes.push_back(h.shape());
    dtypes.push_back(h.dtype());
    inputs.push_back(h);
  }
  return mx::array::make_arrays(std::move(shapes), dtypes,
                                std::make_shared<WriteHistoryRowsMany>(mx::to_stream({}), plan), inputs);
}
} // namespace mtplx_engine
