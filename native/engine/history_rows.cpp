#include "history_rows.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include "mlx/allocator.h"
#include "mlx/backend/cpu/encoder.h"
#include "mlx/backend/metal/device.h"
#include "mlx/ops.h"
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

constexpr auto kCommitKvName = "custom_kernel_mtplx_commit_kv_pair";
constexpr auto kCommitKvSource = R"(
    #include <metal_stdlib>
    using namespace metal;
    kernel void custom_kernel_mtplx_commit_kv_pair(
        device const ushort* in_k [[buffer(0)]],
        device const ushort* in_v [[buffer(1)]],
        device const ushort* patch_k [[buffer(2)]],
        device const ushort* patch_v [[buffer(3)]],
        device const uint* base_idx [[buffer(4)]],
        device const uint* kept_buf [[buffer(5)]],
        device const uint* max_keep_buf [[buffer(6)]],
        device ushort* out_k [[buffer(7)]],
        device ushort* out_v [[buffer(8)]],
        constant uint4& shape [[buffer(9)]],
        constant uint2& ctrl [[buffer(10)]],
        constant ulong* pk_stride [[buffer(11)]],
        constant ulong* pv_stride [[buffer(12)]],
        constant ulong* ik_stride [[buffer(13)]],
        constant ulong* iv_stride [[buffer(14)]],
        uint3 index [[thread_position_in_grid]]) {
        const uint head = index.z % shape.x;
        const uint batch = index.z / shape.x;
        const uint feature = index.x * 4u;
        const ulong bank_base = ulong(index.z) * shape.y * shape.w + feature;
        const uint is_ring = ctrl.y & 1u;
        const uint aligned_k = (ctrl.y >> 1u) & 1u;
        const uint aligned_v = (ctrl.y >> 2u) & 1u;
        const int signed_kept = int(kept_buf[0]);
        const int signed_max = int(max_keep_buf[0]);
        const uint raw_kept = signed_kept > 0 ? uint(signed_kept) : 0u;
        const uint raw_max = signed_max > 0 ? uint(signed_max) : 0u;
        const uint eff_keep = min(min(raw_kept, raw_max), shape.z);
        const int signed_base = int(base_idx[0]);
        const uint base = base_idx[0];
        const bool valid_global = is_ring != 0u ||
            (signed_base >= 0 && ulong(base) + ulong(eff_keep) <= ulong(shape.y));
        if (index.y < eff_keep && valid_global) {
            const uint dst_row = is_ring != 0u
                ? ((base + 1u + index.y) % shape.y)
                : (base + index.y);
            const ulong src_k = batch * pk_stride[0] + head * pk_stride[1] +
                                index.y * pk_stride[2] + feature * pk_stride[3];
            const ulong src_v = batch * pv_stride[0] + head * pv_stride[1] +
                                index.y * pv_stride[2] + feature * pv_stride[3];
            const ushort4 kv_k(
                patch_k[src_k],
                patch_k[src_k + pk_stride[3]],
                patch_k[src_k + 2u * pk_stride[3]],
                patch_k[src_k + 3u * pk_stride[3]]);
            const ushort4 kv_v(
                patch_v[src_v],
                patch_v[src_v + pv_stride[3]],
                patch_v[src_v + 2u * pv_stride[3]],
                patch_v[src_v + 3u * pv_stride[3]]);
            const ulong dst = bank_base + ulong(dst_row) * shape.w;
            *reinterpret_cast<device ushort4*>(out_k + dst) = kv_k;
            *reinterpret_cast<device ushort4*>(out_v + dst) = kv_v;
        }
        // Sole-owned donated buffers skip all unchanged rows with an identical grid.
        if (in_k == out_k && in_v == out_v) return;
        const uint workers = ctrl.x;
        const uint ring_first = is_ring != 0u ? ((base + 1u) % shape.y) : 0u;
        for (ulong row = index.y; row < shape.y; row += workers) {
            bool written = false;
            if (eff_keep > 0u && valid_global) {
                if (is_ring != 0u) {
                    const uint dist = (uint(row) + shape.y - ring_first) % shape.y;
                    written = dist < eff_keep;
                } else {
                    written = row >= ulong(base) && row < ulong(base) + ulong(eff_keep);
                }
            }
            if (written) continue;
            if (in_k != out_k) {
                const ulong sk = batch * ik_stride[0] + head * ik_stride[1] +
                                 row * ik_stride[2] + feature * ik_stride[3];
                const ushort4 old_k = aligned_k
                    ? *reinterpret_cast<const device ushort4*>(in_k + sk)
                    : ushort4(in_k[sk], in_k[sk + ik_stride[3]],
                              in_k[sk + 2u * ik_stride[3]], in_k[sk + 3u * ik_stride[3]]);
                *reinterpret_cast<device ushort4*>(out_k + bank_base + row * shape.w) = old_k;
            }
            if (in_v != out_v) {
                const ulong sv = batch * iv_stride[0] + head * iv_stride[1] +
                                 row * iv_stride[2] + feature * iv_stride[3];
                const ushort4 old_v = aligned_v
                    ? *reinterpret_cast<const device ushort4*>(in_v + sv)
                    : ushort4(in_v[sv], in_v[sv + iv_stride[3]],
                              in_v[sv + 2u * iv_stride[3]], in_v[sv + 3u * iv_stride[3]]);
                *reinterpret_cast<device ushort4*>(out_v + bank_base + row * shape.w) = old_v;
            }
        }
    })";

inline const uint8_t* raw_bytes(const mx::array& a) {
  return static_cast<const uint8_t*>(
             mx::allocator::Buffer(const_cast<void*>(a.buffer().ptr())).raw_ptr()) +
      a.offset();
}

inline uint8_t* raw_bytes_mut(mx::array& a) {
  return static_cast<uint8_t*>(
             mx::allocator::Buffer(const_cast<void*>(a.buffer().ptr())).raw_ptr()) +
      a.offset();
}

inline uint32_t read_u32_scalar_cpu(const mx::array& a) {
  const uint8_t* ptr = raw_bytes(a);
  uint32_t bits = 0;
  std::memcpy(&bits, ptr, sizeof(uint32_t));
  return bits;
}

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

// make_arrays gives each sibling its own input references. Keep the evaluator's
// list until MLX detaches it, and let is_donatable see all external owners.
void release_sibling_inputs(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) {
  for (auto& out : outputs) {
    if (&out.inputs() != &inputs) out.inputs().clear();
  }
}

class CommitKvPair final : public mx::Primitive {
 public:
  CommitKvPair(mx::Stream stream, bool is_ring) : mx::Primitive(stream), is_ring_(is_ring) {}
  const char* name() const override { return kCommitKvName; }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* rhs = dynamic_cast<const CommitKvPair*>(&other);
    return rhs != nullptr && rhs->is_ring_ == is_ring_;
  }
  std::vector<mx::Shape> output_shapes(const std::vector<mx::array>& inputs) override {
    return {inputs[0].shape(), inputs[1].shape()};
  }

  void eval_cpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
    // A bank grow, row projection or bound can still be queued on this stream.
    // Allocate the result now and read the inputs only after their producers.
    for (auto& out : outputs) out.set_data(mx::allocator::malloc(out.nbytes()));
    mx::cpu::get_command_encoder(stream()).dispatch([inputs, outputs, ring = is_ring_]() mutable {
      commit_cpu(inputs, outputs, ring);
    });
  }

  static void commit_cpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs, bool is_ring) {
    const auto& in_k = inputs[0];
    const auto& in_v = inputs[1];
    const auto& new_k = inputs[2];
    const auto& new_v = inputs[3];
    auto& out_k = outputs[0];
    auto& out_v = outputs[1];

    const uint32_t B = uint32_t(in_k.shape(0));
    const uint32_t H = uint32_t(in_k.shape(1));
    const uint32_t S = uint32_t(in_k.shape(2));
    const uint32_t R = uint32_t(new_k.shape(2));
    const uint32_t D = uint32_t(in_k.shape(3));

    auto copy_history = [&](const mx::array& src, mx::array& dst) {
      const auto* sptr = reinterpret_cast<const uint16_t*>(raw_bytes(src));
      auto* dptr = reinterpret_cast<uint16_t*>(raw_bytes_mut(dst));
      if (src.flags().row_contiguous) {
        std::memcpy(dptr, sptr, dst.nbytes());
        return;
      }
      const auto& st = src.strides();
      for (uint32_t b = 0; b < B; ++b) {
        for (uint32_t h = 0; h < H; ++h) {
          for (uint32_t r = 0; r < S; ++r) {
            const size_t dst_row = ((size_t(b) * H + h) * S + r) * D;
            const int64_t src_row = b * st[0] + h * st[1] + r * st[2];
            for (uint32_t d = 0; d < D; ++d) {
              dptr[dst_row + d] = sptr[src_row + d * st[3]];
            }
          }
        }
      }
    };

    copy_history(in_k, out_k);
    copy_history(in_v, out_v);

    const uint32_t base_bits = read_u32_scalar_cpu(inputs[4]);
    const int32_t kept_signed = static_cast<int32_t>(read_u32_scalar_cpu(inputs[5]));
    const int32_t max_signed = static_cast<int32_t>(read_u32_scalar_cpu(inputs[6]));
    const uint32_t raw_kept = kept_signed > 0 ? uint32_t(kept_signed) : 0u;
    const uint32_t raw_max = max_signed > 0 ? uint32_t(max_signed) : 0u;
    const uint32_t eff_keep = std::min({raw_kept, raw_max, R});
    const bool valid_global = is_ring ||
        (static_cast<int32_t>(base_bits) >= 0 && uint64_t(base_bits) + eff_keep <= uint64_t(S));
    if (eff_keep == 0u || !valid_global) {
      return;
    }

    auto patch_one = [&](const mx::array& patch, mx::array& dst) {
      const auto* pptr = reinterpret_cast<const uint16_t*>(raw_bytes(patch));
      auto* dptr = reinterpret_cast<uint16_t*>(raw_bytes_mut(dst));
      const auto& pst = patch.strides();
      for (uint32_t b = 0; b < B; ++b) {
        for (uint32_t h = 0; h < H; ++h) {
          for (uint32_t r = 0; r < eff_keep; ++r) {
            const uint32_t dst_row_idx = is_ring ? ((base_bits + 1u + r) % S) : (base_bits + r);
            const size_t dst_off = ((size_t(b) * H + h) * S + dst_row_idx) * D;
            const int64_t src_off = b * pst[0] + h * pst[1] + r * pst[2];
            if (pst[3] == 1) {
              std::memcpy(dptr + dst_off, pptr + src_off, size_t(D) * sizeof(uint16_t));
            } else {
              for (uint32_t d = 0; d < D; ++d) {
                dptr[dst_off + d] = pptr[src_off + d * pst[3]];
              }
            }
          }
        }
      }
    };

    patch_one(new_k, out_k);
    patch_one(new_v, out_v);
  }

  void eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
    release_sibling_inputs(inputs, outputs);
    const auto& in_k = inputs[0];
    const auto& in_v = inputs[1];
    const auto& new_k = inputs[2];
    const auto& new_v = inputs[3];
    auto& out_k = outputs[0];
    auto& out_v = outputs[1];

    const uint32_t aligned_k = (in_k.flags().row_contiguous && in_k.offset() % 8 == 0) ? 1u : 0u;
    const uint32_t aligned_v = (in_v.flags().row_contiguous && in_v.offset() % 8 == 0) ? 1u : 0u;
    if (aligned_k && in_k.is_donatable()) {
      out_k.copy_shared_buffer(in_k);
    } else {
      out_k.set_data(mx::allocator::malloc(out_k.nbytes()));
    }
    if (aligned_v && in_v.is_donatable()) {
      out_v.copy_shared_buffer(in_v);
    } else {
      out_v.set_data(mx::allocator::malloc(out_v.nbytes()));
    }

    auto& device = mx::metal::device(stream().device);
    auto* library = device.get_library(kCommitKvName, [] { return std::string(kCommitKvSource); });
    auto* kernel = device.get_kernel(kCommitKvName, library);
    auto& encoder = mx::metal::get_command_encoder(stream());
    encoder.set_compute_pipeline_state(kernel);
    encoder.set_input_array(in_k, 0);
    encoder.set_input_array(in_v, 1);
    encoder.set_input_array(new_k, 2);
    encoder.set_input_array(new_v, 3);
    encoder.set_input_array(inputs[4], 4);
    encoder.set_input_array(inputs[5], 5);
    encoder.set_input_array(inputs[6], 6);
    encoder.set_output_array(out_k, 7);
    encoder.set_output_array(out_v, 8);
    const uint32_t shape[] = {
        uint32_t(in_k.shape(1)),
        uint32_t(in_k.shape(2)),
        uint32_t(new_k.shape(2)),
        uint32_t(in_k.shape(3)),
    };
    const uint32_t workers = std::min(shape[1], std::max(shape[2], 64u));
    const uint32_t flags = (is_ring_ ? 1u : 0u) | (aligned_k << 1u) | (aligned_v << 2u);
    const uint32_t ctrl[] = {workers, flags};
    encoder.set_bytes(shape, 4, 9);
    encoder.set_bytes(ctrl, 2, 10);
    encoder.set_vector_bytes(new_k.strides(), 11);
    encoder.set_vector_bytes(new_v.strides(), 12);
    encoder.set_vector_bytes(in_k.strides(), 13);
    encoder.set_vector_bytes(in_v.strides(), 14);
    MTL::Size grid(shape[3] / 4, workers, size_t(in_k.shape(0)) * shape[0]);
    const uint32_t max_tpg = uint32_t(kernel->maxTotalThreadsPerThreadgroup());
    const uint32_t tg_x = std::min<uint32_t>(uint32_t(grid.width), max_tpg);
    const uint32_t tg_y = std::min<uint32_t>(workers, std::max<uint32_t>(1u, std::min<uint32_t>(8u, max_tpg / tg_x)));
    encoder.dispatch_threads(grid, MTL::Size(tg_x, tg_y, 1));
  }

 private:
  bool is_ring_;
};

// Packed per-input strides (4 x int64) and shapes (4 x uint32) for strided atomic kernels.
struct PackedInputMeta {
  int64_t strides[4];
  uint32_t shapes[4];
};

class AtomicMetalLaunch final : public mx::Primitive {
 public:
  AtomicMetalLaunch(
      mx::Stream stream,
      std::string kernel_name,
      std::string source,
      std::vector<mx::Shape> output_shapes,
      std::vector<uint64_t> scratch_bytes,
      uint32_t counter_uints,
      const uint64_t grid[3],
      const uint64_t group[3],
      bool dispatch_threads,
      bool pass_meta)
      : mx::Primitive(stream),
        kernel_name_(std::move(kernel_name)),
        source_(std::move(source)),
        output_shapes_(std::move(output_shapes)),
        scratch_bytes_(std::move(scratch_bytes)),
        counter_uints_(counter_uints),
        dispatch_threads_(dispatch_threads),
        pass_meta_(pass_meta) {
    for (int i = 0; i < 3; ++i) {
      grid_[i] = grid[i];
      group_[i] = group[i];
    }
  }

  const char* name() const override { return kernel_name_.c_str(); }

  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* rhs = dynamic_cast<const AtomicMetalLaunch*>(&other);
    if (rhs == nullptr) return false;
    return kernel_name_ == rhs->kernel_name_ &&
        output_shapes_ == rhs->output_shapes_ &&
        scratch_bytes_ == rhs->scratch_bytes_ &&
        counter_uints_ == rhs->counter_uints_ &&
        dispatch_threads_ == rhs->dispatch_threads_ &&
        pass_meta_ == rhs->pass_meta_ &&
        grid_[0] == rhs->grid_[0] && grid_[1] == rhs->grid_[1] && grid_[2] == rhs->grid_[2] &&
        group_[0] == rhs->group_[0] && group_[1] == rhs->group_[1] && group_[2] == rhs->group_[2];
  }

  std::vector<mx::Shape> output_shapes(const std::vector<mx::array>&) override {
    return output_shapes_;
  }

  void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::invalid_argument("launch_atomic requires a Metal stream");
  }

  void eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
    auto& device = mx::metal::device(stream().device);
    const std::string src_copy = source_;
    auto* library = device.get_library(kernel_name_, [&src_copy] { return src_copy; });
    auto* kernel = device.get_kernel(kernel_name_, library);
    auto& encoder = mx::metal::get_command_encoder(stream());
    encoder.set_compute_pipeline_state(kernel);

    int slot = 0;
    for (const auto& inp : inputs) {
      encoder.set_input_array(inp, slot++);
    }
    for (auto& out : outputs) {
      out.set_data(mx::allocator::malloc(out.nbytes()));
      encoder.set_output_array(out, slot++);
    }
    // Device-only temporary scratch buffers (classified Role::Temp by builder.py and pooled).
    for (uint64_t bytes : scratch_bytes_) {
      const uint64_t n_u32 = std::max<uint64_t>(1u, (bytes + 3u) / 4u);
      mx::array tmp({int32_t(n_u32)}, mx::uint32, nullptr, {});
      tmp.set_data(mx::allocator::malloc(n_u32 * 4u));
      encoder.set_output_array(tmp, slot++);
      encoder.add_temporary(std::move(tmp));
    }
    // Host-zeroed atomic counter buffer bound at two slots (const read + atomic rw) so
    // builder.py classifies it as Role::Seed (zero GPU fill launches in MLX and native replay).
    // Allocate a dedicated MTL::Buffer outside MLX's pooled allocator so it can NEVER alias a
    // freed temporary from an earlier launch in the same recording (which would misclassify
    // the counter as Role::Temp instead of Role::Seed and leave stale counter values on replay).
    const uint32_t n_cnt = std::max<uint32_t>(1u, counter_uints_);
    const size_t req_bytes = size_t(n_cnt) * sizeof(uint32_t);
    MTL::Buffer* raw_cnt =
        device.mtl_device()->newBuffer(req_bytes, MTL::ResourceStorageModeShared);
    if (raw_cnt == nullptr) {
      throw std::runtime_error("launch_atomic: failed to allocate Metal atomic counter buffer");
    }
    std::memset(raw_cnt->contents(), 0, size_t(raw_cnt->length()));
    mx::array counter({int32_t(n_cnt)}, mx::uint32, nullptr, {});
    counter.set_data(
        mx::allocator::Buffer{static_cast<void*>(raw_cnt)},
        [](mx::allocator::Buffer buf) {
          if (buf.ptr() != nullptr) {
            static_cast<MTL::Buffer*>(buf.ptr())->release();
          }
        });
    encoder.set_input_array(counter, slot++);
    encoder.set_output_array(counter, slot++);
    encoder.add_temporary(std::move(counter));

    if (pass_meta_) {
      std::vector<PackedInputMeta> meta(inputs.size());
      for (size_t i = 0; i < inputs.size(); ++i) {
        PackedInputMeta& m = meta[i];
        for (int d = 0; d < 4; ++d) {
          m.strides[d] = 0;
          m.shapes[d] = 1;
        }
        const int nd = std::min<int>(4, int(inputs[i].ndim()));
        for (int d = 0; d < nd; ++d) {
          m.strides[d] = inputs[i].strides(d);
          m.shapes[d] = uint32_t(inputs[i].shape(d));
        }
      }
      encoder.set_bytes(meta.data(), meta.size(), slot++);
    }

    MTL::Size mtl_grid(grid_[0], grid_[1], grid_[2]);
    MTL::Size mtl_group(group_[0], group_[1], group_[2]);
    if (dispatch_threads_) {
      encoder.dispatch_threads(mtl_grid, mtl_group);
    } else {
      encoder.dispatch_threadgroups(mtl_grid, mtl_group);
    }
  }

 private:
  std::string kernel_name_;
  std::string source_;
  std::vector<mx::Shape> output_shapes_;
  std::vector<uint64_t> scratch_bytes_;
  uint32_t counter_uints_;
  uint64_t grid_[3];
  uint64_t group_[3];
  bool dispatch_threads_;
  bool pass_meta_;
};

bool valid_scalar_index(const mx::array& a) {
  return (a.dtype() == mx::uint32 || a.dtype() == mx::int32) && a.size() == 1 && a.ndim() <= 1;
}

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
    release_sibling_inputs(inputs, outputs);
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

std::pair<mx::array, mx::array> commit_kv_pair(
    const mx::array& keys,
    const mx::array& values,
    const mx::array& new_k,
    const mx::array& new_v,
    const mx::array& base_idx,
    const mx::array& kept,
    const mx::array& max_keep,
    bool is_ring) {
  if (keys.ndim() != 4 || values.ndim() != 4 || new_k.ndim() != 4 || new_v.ndim() != 4 ||
      keys.shape() != values.shape() || new_k.shape() != new_v.shape() ||
      keys.shape(0) != new_k.shape(0) || keys.shape(1) != new_k.shape(1) ||
      keys.shape(3) != new_k.shape(3) || keys.shape(3) % 4 != 0 ||
      !new_k.size() || keys.shape(2) < new_k.shape(2) ||
      keys.dtype() != values.dtype() || keys.dtype() != new_k.dtype() ||
      keys.dtype() != new_v.dtype() ||
      (keys.dtype() != mx::float16 && keys.dtype() != mx::bfloat16) ||
      !valid_scalar_index(base_idx) || !valid_scalar_index(kept) || !valid_scalar_index(max_keep)) {
    throw std::invalid_argument("commit_kv_pair: incompatible KV cache, rows or bounds");
  }
  auto outs = mx::array::make_arrays(
      {keys.shape(), values.shape()},
      {keys.dtype(), values.dtype()},
      std::make_shared<CommitKvPair>(mx::to_stream({}), is_ring),
      {keys, values, new_k, new_v, base_idx, kept, max_keep});
  return {std::move(outs[0]), std::move(outs[1])};
}

std::vector<mx::array> launch_atomic(
    const std::string& kernel_name,
    const std::string& source,
    const std::vector<mx::array>& inputs,
    const std::vector<mx::Shape>& output_shapes,
    const std::vector<mx::Dtype>& output_dtypes,
    const std::vector<uint64_t>& scratch_bytes,
    uint32_t counter_uints,
    const uint64_t grid[3],
    const uint64_t group[3],
    bool dispatch_threads,
    bool pass_meta) {
  if (output_shapes.size() != output_dtypes.size() || output_shapes.empty()) {
    throw std::invalid_argument("launch_atomic: output_shapes and output_dtypes must be non-empty and match");
  }
  const size_t total_slots = inputs.size() + output_shapes.size() + scratch_bytes.size() + 2 + (pass_meta ? 1 : 0);
  if (total_slots > 31) {
    throw std::invalid_argument("launch_atomic: buffer slots exceed Metal limit (31)");
  }
  if (counter_uints == 0 || uint64_t(counter_uints) * 4u > 64 * 1024) {
    throw std::invalid_argument("launch_atomic: counter_uints must be in [1, 16384]");
  }
  // Ensure contiguous inputs when pass_meta is false (caller expects packed arrays).
  std::vector<mx::array> prepared;
  prepared.reserve(inputs.size());
  for (const auto& inp : inputs) {
    if (!pass_meta && !inp.flags().row_contiguous) {
      prepared.push_back(mx::contiguous(inp));
    } else {
      prepared.push_back(inp);
    }
  }
  auto prim = std::make_shared<AtomicMetalLaunch>(
      mx::to_stream({}),
      kernel_name,
      source,
      output_shapes,
      scratch_bytes,
      counter_uints,
      grid,
      group,
      dispatch_threads,
      pass_meta);
  return mx::array::make_arrays(output_shapes, output_dtypes, std::move(prim), prepared);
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
