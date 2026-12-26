// The Python module mtplx._engine.
//
// Thin by design: Python owns the policy (what to record, how a trace becomes
// a program, when to fall back) and this file moves data across.  The module
// shares MLX's array type with mlx.core, so it has to be built with the same
// nanobind MLX was built with and in MLX's type domain.

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "../engine/batch_mtp.h"
#include "../engine/batch_mtp_copy.h"
#import "../engine/dense_replay.h"
#import "../engine/executor.h"
#import "../engine/expert_stream.h"
#include "../engine/history_rows.h"
#include "../engine/side_by_side.h"
#include "../engine/traced_graph.h"
#include "../engine/ple_ssd.h"
#import "../engine/v3_metal_registry.h"
#import "../engine/v3_round_builder.h"

#include <mach-o/dyld.h>
#include <cstdlib>
#include <cstring>
#include <new>
#include <optional>
#include <stdexcept>

#include "mlx/allocator.h"
#include "mlx/memory.h"
#include "mlx/ops.h"
#include "mlx/transforms.h"

namespace nb = nanobind;
using namespace nb::literals;
using namespace mtplx_engine;

void bind_copy_lane(nb::module_& m);  // copy_lane.cpp

#ifndef MTPLX_ENGINE_VERSION
#define MTPLX_ENGINE_VERSION "0.0.0"
#endif
#ifndef MTPLX_ENGINE_MLX_VERSION
#define MTPLX_ENGINE_MLX_VERSION "unknown"
#endif
#ifndef MTPLX_ENGINE_NANOBIND_VERSION
#define MTPLX_ENGINE_NANOBIND_VERSION "unknown"
#endif

namespace {

// Bumped whenever the Python side has to change with this file.
constexpr int kNativeApi = 2;

struct PyTrace {
  std::unique_ptr<Trace> trace;
};

struct PyProgram {
  std::shared_ptr<Program> program;
};

// Keeps the Metal buffers of described arrays alive (not the arrays), so a
// buffer address taken before a recording cannot be handed to another buffer.
struct PyHeld {
  std::vector<id<MTLBuffer>> buffers;
};

struct PyEngine {
  std::unique_ptr<Engine> engine;
  std::string label;
  bool validate = false;
};

struct PyV3Registry {
  std::shared_ptr<V3MetalRegistry> registry;
};

struct PyV3RoundBuilder {
  std::unique_ptr<V3RoundBuilder> builder;
};

struct PleWritableBuf;

struct PyPleAsyncHandle {
  std::shared_ptr<PleAsyncTask> task;
  bool joined = false;
  nb::object out_obj = nb::none();
  std::unique_ptr<PleWritableBuf> ext_buf;
  bool has_external_out = false;

  PyPleAsyncHandle(
      std::shared_ptr<PleAsyncTask> t,
      bool is_joined,
      nb::object out = nb::none(),
      std::unique_ptr<PleWritableBuf> ext = nullptr,
      bool has_ext = false);
  PyPleAsyncHandle(const PyPleAsyncHandle&) = delete;
  PyPleAsyncHandle& operator=(const PyPleAsyncHandle&) = delete;
  PyPleAsyncHandle(PyPleAsyncHandle&& other) noexcept;
  PyPleAsyncHandle& operator=(PyPleAsyncHandle&& other) noexcept;
  ~PyPleAsyncHandle();
};

struct PyPleSsdTable {
  std::shared_ptr<PleSsdTable> table;
};

struct PyExpertBank {
  std::shared_ptr<ExpertBank> bank;
};

struct PyExpertLater {
  std::shared_ptr<LaterValue> later;
};

alignas(64) uint8_t g_ple_empty_sentinel[64] = {};

nb::dlpack::dtype ple_raw_dlpack_dtype(PleDtype dt) {
  switch (dt) {
    case PleDtype::kU32:
      return nb::dtype<uint32_t>();
    case PleDtype::kBF16:
    case PleDtype::kF16:
    case PleDtype::kU16:
      return nb::dtype<uint16_t>();
    case PleDtype::kF32:
      return nb::dtype<float>();
    case PleDtype::kU8:
      return nb::dtype<uint8_t>();
  }
  return nb::dtype<uint8_t>();
}

nb::dlpack::dtype ple_dequant_dlpack_dtype(PleDtype dt) {
  if (dt == PleDtype::kF16) {
    return nb::dlpack::dtype{
        static_cast<uint8_t>(nb::dlpack::dtype_code::Float), 16, 1};
  }
  if (dt == PleDtype::kF32) {
    return nb::dtype<float>();
  }
  // NumPy carries bfloat16 as raw uint16 bits (zero-copy .view(mx.bfloat16)).
  return nb::dtype<uint16_t>();
}

mx::Dtype ple_mlx_float_dtype(PleDtype dt) {
  if (dt == PleDtype::kBF16) return mx::bfloat16;
  if (dt == PleDtype::kF16) return mx::float16;
  if (dt == PleDtype::kF32) return mx::float32;
  throw nb::value_error("PleSsdTable: MLX output dtype must be bf16, f16, or f32");
}

PleDtype parse_ple_dtype_arg(const std::string& name, const char* label) {
  PleDtype dt = PleDtype::kBF16;
  if (!ple_dtype_from_name(name, &dt)) {
    throw nb::value_error((std::string("PleSsdTable: unsupported ") + label + ": " + name).c_str());
  }
  return dt;
}

PleDtype resolve_dequant_out_dtype(const PleSsdTable& tbl, nb::handle out_dtype_obj) {
  if (out_dtype_obj.is_none()) {
    return tbl.scales_dtype();
  }
  const std::string s = nb::cast<std::string>(out_dtype_obj);
  if (s.empty() || s == "auto") {
    return tbl.scales_dtype();
  }
  const PleDtype dt = parse_ple_dtype_arg(s, "out_dtype");
  if (!ple_dtype_is_float(dt)) {
    throw nb::value_error("PleSsdTable: out_dtype must be bf16, f16, or f32");
  }
  return dt;
}

nb::object wrap_ple_2d(PleAlignedBuffer&& buf, size_t rows, size_t cols, nb::dlpack::dtype dt) {
  size_t shape[2] = {rows, cols};
  if (rows == 0 || cols == 0) {
    nb::ndarray<nb::numpy> arr(
        g_ple_empty_sentinel, 2, shape, nb::handle{}, nullptr, dt, nb::device::cpu::value, 0, 'C');
    return nb::cast(std::move(arr));
  }
  uint8_t* raw = buf.release();
  nb::capsule owner(raw, [](void* p) noexcept { std::free(p); });
  nb::ndarray<nb::numpy> arr(
      raw, 2, shape, owner, nullptr, dt, nb::device::cpu::value, 0, 'C');
  return nb::cast(std::move(arr));
}

char strip_format_endian(const char* fmt) noexcept {
  if (fmt == nullptr || fmt[0] == '\0') {
    return 'B';
  }
  if (fmt[0] == '@' || fmt[0] == '=' || fmt[0] == '<' || fmt[0] == '>' || fmt[0] == '!') {
    return fmt[1];
  }
  return fmt[0];
}

// Holds row IDs with zero-copy on C-contiguous int64/uint64 buffers and zero heap
// allocation for <= 512 int32/uint32 elements.
struct PleRowIdsView {
  static constexpr size_t kStackCap = 512;
  Py_buffer view{};
  bool has_view = false;
  uint64_t stack_buf[kStackCap];
  std::vector<uint64_t> heap_buf;
  const uint64_t* ptr = nullptr;
  size_t count = 0;

  PleRowIdsView() = default;
  ~PleRowIdsView() { release(); }
  PleRowIdsView(const PleRowIdsView&) = delete;
  PleRowIdsView& operator=(const PleRowIdsView&) = delete;

  void release() noexcept {
    if (has_view) {
      PyBuffer_Release(&view);
      has_view = false;
    }
  }

  static void check_integer_format(char code, Py_ssize_t itemsize, bool* is_signed) {
    switch (code) {
      case 'q':
      case 'l':
      case 'i':
      case 'h':
      case 'b':
        *is_signed = true;
        if (itemsize == 1 || itemsize == 2 || itemsize == 4 || itemsize == 8) return;
        break;
      case 'Q':
      case 'L':
      case 'I':
      case 'H':
      case 'B':
        *is_signed = false;
        if (itemsize == 1 || itemsize == 2 || itemsize == 4 || itemsize == 8) return;
        break;
      default:
        break;
    }
    throw nb::type_error("PleSsdTable: row_ids must have an integer dtype");
  }

  static uint64_t read_elem(const uint8_t* p, Py_ssize_t itemsize, bool is_signed) {
    if (is_signed) {
      int64_t v = 0;
      if (itemsize == 8) {
        std::memcpy(&v, p, 8);
      } else if (itemsize == 4) {
        int32_t t = 0;
        std::memcpy(&t, p, 4);
        v = t;
      } else if (itemsize == 2) {
        int16_t t = 0;
        std::memcpy(&t, p, 2);
        v = t;
      } else {
        int8_t t = 0;
        std::memcpy(&t, p, 1);
        v = t;
      }
      if (v < 0) {
        throw std::out_of_range("PleSsdTable: negative row_id: " + std::to_string(v));
      }
      return static_cast<uint64_t>(v);
    }
    uint64_t u = 0;
    if (itemsize == 8) {
      std::memcpy(&u, p, 8);
    } else if (itemsize == 4) {
      uint32_t t = 0;
      std::memcpy(&t, p, 4);
      u = t;
    } else if (itemsize == 2) {
      uint16_t t = 0;
      std::memcpy(&t, p, 2);
      u = t;
    } else {
      u = *p;
    }
    return u;
  }

  uint64_t* alloc_dst(size_t n) {
    if (n <= kStackCap) {
      return stack_buf;
    }
    heap_buf.resize(n);
    return heap_buf.data();
  }

  void bind(nb::handle obj) {
    if (PyObject_CheckBuffer(obj.ptr())) {
      if (PyObject_GetBuffer(obj.ptr(), &view, PyBUF_STRIDES | PyBUF_FORMAT) != 0) {
        throw nb::python_error();
      }
      has_view = true;
      const char* fmt = view.format ? view.format : "B";
      if (fmt[0] == '>' || fmt[0] == '!') {
        throw nb::type_error("PleSsdTable: big-endian row_ids are not supported");
      }
      const char code = strip_format_endian(fmt);
      bool is_signed = false;
      check_integer_format(code, view.itemsize, &is_signed);

      const size_t total =
          (view.itemsize > 0) ? static_cast<size_t>(view.len / view.itemsize) : 0;
      count = total;
      if (total == 0) {
        ptr = nullptr;
        return;
      }
      const bool c_contig = PyBuffer_IsContiguous(&view, 'C') != 0;
      if (c_contig && view.itemsize == 8 && (reinterpret_cast<uintptr_t>(view.buf) % 8 == 0)) {
        // Two's complement negative int64 has bit 63 set (>= 2^63 > max off_t file size),
        // so PleSsdTable's unsigned rid >= num_rows check catches every negative ID zero-copy.
        ptr = reinterpret_cast<const uint64_t*>(view.buf);
        return;
      }
      uint64_t* dst = alloc_dst(total);
      const auto* base = static_cast<const uint8_t*>(view.buf);
      if (c_contig) {
        for (size_t i = 0; i < total; ++i) {
          dst[i] = read_elem(base + i * static_cast<size_t>(view.itemsize), view.itemsize, is_signed);
        }
      } else if (view.ndim == 1) {
        const Py_ssize_t st = view.strides[0];
        for (size_t i = 0; i < total; ++i) {
          dst[i] = read_elem(base + static_cast<Py_ssize_t>(i) * st, view.itemsize, is_signed);
        }
      } else {
        // General N-D strided walk.
        const int nd = view.ndim;
        std::vector<Py_ssize_t> coord(static_cast<size_t>(nd), 0);
        for (size_t i = 0; i < total; ++i) {
          Py_ssize_t byte_off = 0;
          for (int d = 0; d < nd; ++d) {
            byte_off += coord[static_cast<size_t>(d)] * view.strides[d];
          }
          dst[i] = read_elem(base + byte_off, view.itemsize, is_signed);
          for (int d = nd - 1; d >= 0; --d) {
            if (++coord[static_cast<size_t>(d)] < view.shape[d]) break;
            coord[static_cast<size_t>(d)] = 0;
          }
        }
      }
      ptr = dst;
      release();
      return;
    }

    if (PySequence_Check(obj.ptr()) && !PyUnicode_Check(obj.ptr()) && !PyBytes_Check(obj.ptr())) {
      nb::sequence seq = nb::borrow<nb::sequence>(obj);
      const size_t n = nb::len(seq);
      count = n;
      if (n == 0) {
        ptr = nullptr;
        return;
      }
      uint64_t* dst = alloc_dst(n);
      for (size_t i = 0; i < n; ++i) {
        nb::object item = seq[i];
        if (PyBool_Check(item.ptr()) || !PyLong_Check(item.ptr())) {
          throw nb::type_error("PleSsdTable: row_ids sequence elements must be ints");
        }
        int overflow = 0;
        const long long v = PyLong_AsLongLongAndOverflow(item.ptr(), &overflow);
        if (overflow < 0 || (overflow == 0 && v < 0)) {
          throw std::out_of_range("PleSsdTable: negative row_id");
        }
        if (overflow > 0) {
          const unsigned long long u = PyLong_AsUnsignedLongLong(item.ptr());
          if (PyErr_Occurred()) {
            PyErr_Clear();
            throw std::out_of_range("PleSsdTable: row_id exceeds uint64 range");
          }
          dst[i] = static_cast<uint64_t>(u);
        } else {
          dst[i] = static_cast<uint64_t>(v);
        }
      }
      ptr = dst;
      return;
    }

    throw nb::type_error("PleSsdTable: row_ids must be an integer array/buffer or sequence");
  }

  std::vector<uint64_t> copy_to_vec() const {
    if (count == 0) return {};
    return std::vector<uint64_t>(ptr, ptr + count);
  }
};

struct PleU32IndicesView {
  Py_buffer view{};
  bool has_view = false;
  std::vector<uint32_t> heap_buf;
  const uint32_t* ptr = nullptr;
  size_t count = 0;

  ~PleU32IndicesView() {
    if (has_view) {
      PyBuffer_Release(&view);
    }
  }

  void bind(nb::handle obj) {
    if (!PyObject_CheckBuffer(obj.ptr())) {
      throw nb::type_error("PleSsdTable: inverse must be an integer buffer/array");
    }
    if (PyObject_GetBuffer(obj.ptr(), &view, PyBUF_STRIDES | PyBUF_FORMAT) != 0) {
      throw nb::python_error();
    }
    has_view = true;
    const char* fmt = view.format ? view.format : "B";
    if (fmt[0] == '>' || fmt[0] == '!') {
      throw nb::type_error("PleSsdTable: big-endian inverse indices are not supported");
    }
    bool is_signed = false;
    PleRowIdsView::check_integer_format(strip_format_endian(fmt), view.itemsize, &is_signed);
    count = (view.itemsize > 0) ? static_cast<size_t>(view.len / view.itemsize) : 0;
    if (count == 0) {
      ptr = nullptr;
      return;
    }
    const bool c_contig = PyBuffer_IsContiguous(&view, 'C') != 0;
    if (c_contig && !is_signed && view.itemsize == 4 &&
        (reinterpret_cast<uintptr_t>(view.buf) % 4 == 0)) {
      ptr = reinterpret_cast<const uint32_t*>(view.buf);
      return;
    }
    heap_buf.resize(count);
    const auto* base = static_cast<const uint8_t*>(view.buf);
    if (c_contig) {
      for (size_t i = 0; i < count; ++i) {
        const uint64_t v =
            PleRowIdsView::read_elem(base + i * static_cast<size_t>(view.itemsize), view.itemsize, is_signed);
        if (v > std::numeric_limits<uint32_t>::max()) {
          throw std::out_of_range("PleSsdTable: inverse index exceeds uint32");
        }
        heap_buf[i] = static_cast<uint32_t>(v);
      }
    } else if (view.ndim == 1) {
      for (size_t i = 0; i < count; ++i) {
        const uint64_t v = PleRowIdsView::read_elem(
            base + static_cast<Py_ssize_t>(i) * view.strides[0], view.itemsize, is_signed);
        if (v > std::numeric_limits<uint32_t>::max()) {
          throw std::out_of_range("PleSsdTable: inverse index exceeds uint32");
        }
        heap_buf[i] = static_cast<uint32_t>(v);
      }
    } else {
      throw nb::value_error("PleSsdTable: multi-dimensional non-contiguous inverse is not supported");
    }
    ptr = heap_buf.data();
    PyBuffer_Release(&view);
    has_view = false;
  }
};

struct PleWritableBuf {
  Py_buffer view{};
  bool has_view = false;
  std::optional<mx::array> mlx_pin;
  uint8_t* ptr = nullptr;
  bool provided = false;

  ~PleWritableBuf() {
    if (has_view) {
      PyBuffer_Release(&view);
    }
  }

  void bind(nb::handle obj, size_t expected_bytes, const char* label) {
    if (obj.is_none()) {
      provided = false;
      ptr = nullptr;
      return;
    }
    provided = true;
    if (nb::isinstance<mx::array>(obj)) {
      mx::array* a = nb::inst_ptr<mx::array>(obj);
      if (!a->is_available()) {
        throw nb::value_error(
            (std::string("PleSsdTable: MLX output buffer '") + label +
             "' must be evaluated and available")
                .c_str());
      }
      if (!a->flags().row_contiguous) {
        throw nb::value_error(
            (std::string("PleSsdTable: MLX output buffer '") + label + "' must be row-contiguous").c_str());
      }
      if (a->nbytes() != expected_bytes) {
        throw nb::value_error(
            (std::string("PleSsdTable: MLX output buffer '") + label + "' nbytes mismatch: expected " +
             std::to_string(expected_bytes) + ", got " + std::to_string(a->nbytes()))
                .c_str());
      }
      if (expected_bytes == 0) {
        ptr = nullptr;
        return;
      }
      // Retain a value copy of mx::array so the backing Metal buffer stays alive
      // even if Python replaces the wrapper's descriptor (e.g. slice-assign).
      mlx_pin.emplace(*a);
      void* raw = mx::allocator::Buffer(const_cast<void*>(mlx_pin->buffer().ptr())).raw_ptr();
      if (raw == nullptr) {
        mlx_pin.reset();
        throw nb::value_error(
            (std::string("PleSsdTable: MLX output buffer '") + label + "' has no host pointer").c_str());
      }
      ptr = static_cast<uint8_t*>(raw) + mlx_pin->offset();
      return;
    }
    if (PyObject_GetBuffer(obj.ptr(), &view, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) != 0) {
      throw nb::python_error();
    }
    has_view = true;
    if (static_cast<size_t>(view.len) != expected_bytes) {
      throw nb::value_error(
          (std::string("PleSsdTable: output buffer '") + label + "' size mismatch: expected " +
           std::to_string(expected_bytes) + " B, got " + std::to_string(view.len) + " B")
              .c_str());
    }
    ptr = (expected_bytes == 0) ? nullptr : static_cast<uint8_t*>(view.buf);
  }
};

inline PyPleAsyncHandle::PyPleAsyncHandle(
    std::shared_ptr<PleAsyncTask> t,
    bool is_joined,
    nb::object out,
    std::unique_ptr<PleWritableBuf> ext,
    bool has_ext)
    : task(std::move(t)),
      joined(is_joined),
      out_obj(std::move(out)),
      ext_buf(std::move(ext)),
      has_external_out(has_ext) {}

inline PyPleAsyncHandle::PyPleAsyncHandle(PyPleAsyncHandle&& other) noexcept
    : task(std::move(other.task)),
      joined(other.joined),
      out_obj(std::move(other.out_obj)),
      ext_buf(std::move(other.ext_buf)),
      has_external_out(other.has_external_out) {
  other.joined = true;
  other.has_external_out = false;
}

inline PyPleAsyncHandle& PyPleAsyncHandle::operator=(PyPleAsyncHandle&& other) noexcept {
  if (this != &other) {
    if (has_external_out && !joined && task) {
      nb::gil_scoped_release release;
      dispatch_semaphore_wait(task->done_sem, DISPATCH_TIME_FOREVER);
    }
    ext_buf.reset();
    task = std::move(other.task);
    joined = other.joined;
    out_obj = std::move(other.out_obj);
    ext_buf = std::move(other.ext_buf);
    has_external_out = other.has_external_out;
    other.joined = true;
    other.has_external_out = false;
  }
  return *this;
}

inline PyPleAsyncHandle::~PyPleAsyncHandle() {
  if (has_external_out && !joined && task) {
    nb::gil_scoped_release release;
    dispatch_semaphore_wait(task->done_sem, DISPATCH_TIME_FOREVER);
  }
  ext_buf.reset();
}

nb::dict ple_stats_dict(const PleSsdStats& s) {
  nb::dict out;
  out["native_calls"] = s.native_calls;
  out["total_rows"] = s.total_rows;
  out["unique_rows"] = s.unique_rows;
  out["warm_mmap_rows"] = s.warm_mmap_rows;
  out["mmap_warm_rows"] = s.mmap_warm_rows;
  out["hot_cache_hits"] = s.hot_cache_hits;
  out["hot_cache_misses"] = s.hot_cache_misses;
  out["hot_cache_bytes"] = s.hot_cache_bytes;
  out["hot_cache_slots"] = s.hot_cache_slots;
  out["cold_pread_rows"] = s.cold_pread_rows;
  out["hits_memmap"] = s.warm_mmap_rows;
  out["reads_pread"] = s.cold_pread_rows;
  out["coalesced_pread_calls"] = s.coalesced_pread_calls;
  out["weight_pread_calls"] = s.weight_pread_calls;
  out["meta_pread_calls"] = s.meta_pread_calls;
  out["meta_warm_mmap_rows"] = s.meta_warm_mmap_rows;
  out["meta_cold_pread_rows"] = s.meta_cold_pread_rows;
  out["pinned_meta_bytes"] = s.pinned_meta_bytes;
  out["async_calls"] = s.async_calls;
  out["dequant_calls"] = s.dequant_calls;
  out["total_gather_us"] = s.total_gather_us;
  out["last_gather_us"] = s.last_gather_us;
  out["small_mincore_limit"] = s.small_mincore_limit;
  out["pin_metadata"] = s.pin_metadata;
  out["disable_readahead"] = s.disable_readahead;
  out["nocache"] = s.nocache;
  out["disable_readahead_applied"] = s.disable_readahead_applied;
  out["nocache_applied"] = s.nocache_applied;
  out["closed"] = s.closed;
  return out;
}

V3CompileSpec parse_v3_compile_spec(
    const std::string& function_name,
    nb::list constants,
    const std::string& model_id,
    bool fast_math,
    nb::dict extra_defines,
    int chip_tier_override) {
  V3CompileSpec spec;
  spec.function_name = function_name;
  spec.model_id = model_id;
  spec.fast_math = fast_math;
  if (chip_tier_override >= 0 && chip_tier_override <= 3) {
    spec.chip_tier_override = static_cast<mtplx::v3_abi::ChipTier>(chip_tier_override);
  }
  for (nb::handle item : constants) {
    nb::tuple t = nb::cast<nb::tuple>(item);
    if (nb::len(t) != 3) {
      throw nb::value_error("constant entry must be (index, type_str, value)");
    }
    const uint32_t idx = nb::cast<uint32_t>(t[0]);
    const std::string kind = nb::cast<std::string>(t[1]);
    if (kind == "bool") {
      spec.constants.push_back(V3FunctionConstant::make_bool(idx, nb::cast<bool>(t[2])));
    } else if (kind == "u32" || kind == "uint32" || kind == "uint") {
      spec.constants.push_back(V3FunctionConstant::make_u32(idx, nb::cast<uint32_t>(t[2])));
    } else if (kind == "i32" || kind == "int32" || kind == "int") {
      spec.constants.push_back(V3FunctionConstant::make_i32(idx, nb::cast<int32_t>(t[2])));
    } else if (kind == "f32" || kind == "float" || kind == "float32") {
      spec.constants.push_back(V3FunctionConstant::make_f32(idx, nb::cast<float>(t[2])));
    } else if (kind == "u16" || kind == "uint16" || kind == "ushort") {
      spec.constants.push_back(V3FunctionConstant::make_u16(idx, nb::cast<uint16_t>(t[2])));
    } else {
      throw nb::value_error(("unknown function constant type: " + kind).c_str());
    }
  }
  for (auto [k, v] : extra_defines) {
    spec.extra_defines.emplace(nb::cast<std::string>(k), nb::cast<std::string>(nb::str(v)));
  }
  return spec;
}

nb::dict pipeline_handle_dict(const V3PipelineHandle& h) {
  nb::dict out;
  out["cache_key"] = h.cache_key;
  out["library_key"] = h.library_key;
  out["source_hash"] = h.source_hash;
  out["spec_key"] = h.spec_key;
  out["function_name"] = h.function_name;
  out["chip_tier"] = static_cast<uint32_t>(h.chip_tier);
  out["max_threads_per_tg"] = h.max_total_threads_per_threadgroup;
  out["thread_execution_width"] = h.thread_execution_width;
  out["static_tg_bytes"] = h.static_threadgroup_memory_length;
  out["cache_hit"] = h.cache_hit;
  return out;
}

nb::dict caps_dict(const V3DeviceCapabilities& c) {
  nb::dict out;
  out["device_name"] = c.device_name;
  out["gpu_arch"] = c.gpu_arch;
  out["os_build"] = c.os_build;
  out["chip_tier"] = static_cast<uint32_t>(c.chip_tier);
  out["supports_metal4"] = c.supports_metal4;
  out["supports_bfloat"] = c.supports_bfloat;
  out["gpu_cores"] = c.gpu_cores;
  out["recommended_min_tgs"] = c.recommended_min_tgs;
  out["max_buffer_length"] = c.max_buffer_length;
  out["max_threadgroup_memory_length"] = c.max_threadgroup_memory_length;
  return out;
}

nb::dict timing_dict(const V3RoundTiming& t) {
  nb::dict out;
  out["cb0_encode_ns"] = t.cb0_encode_ns;
  out["cb1_encode_ns"] = t.cb1_encode_ns;
  out["overlap_encode_ns"] = t.overlap_encode_ns;
  out["cb0_gpu_ns"] = t.cb0_gpu_ns;
  out["cb1_gpu_ns"] = t.cb1_gpu_ns;
  out["cb_gap_ns"] = t.cb_gap_ns;
  out["wall_ns"] = t.wall_ns;
  out["cb0_epoch"] = t.cb0_epoch;
  out["cb1_epoch"] = t.cb1_epoch;
  out["dispatches_cb0"] = t.dispatches_cb0;
  out["dispatches_cb1"] = t.dispatches_cb1;
  out["grammar_rows_masked"] = t.grammar_rows_masked;
  return out;
}

nb::dict receipt_to_dict(const mtplx::v3_abi::RuntimeReceiptABI& r) {
  nb::dict out;
  out["abi_version"] = r.abi_version;
  out["engine_api_version"] = r.engine_api_version;
  out["engine_active"] = (r.engine_active != 0);
  out["compute_mode"] = (uint32_t)r.compute_mode;
  out["chip_tier"] = (uint32_t)r.chip_tier;
  out["energy_source"] = (uint32_t)r.energy_source;
  out["engine_version"] = std::to_string(r.engine_version_major) + "." +
      std::to_string(r.engine_version_minor) + "." + std::to_string(r.engine_version_patch);
  out["native_round_pct"] = r.native_round_pct;
  out["total_rounds"] = r.total_rounds;
  out["native_rounds"] = r.native_rounds;
  out["decline_count"] = r.decline_count;
  out["top_decline_reason_code"] = r.top_decline_reason_code;
  out["top_decline_reason_count"] = r.top_decline_reason_count;
  out["compile_count"] = r.compile_count;
  out["rerecord_count"] = r.rerecord_count;
  out["pipelines_created_while_serving"] = r.pipelines_created_while_serving;
  out["custom_metal_dispatches"] = r.custom_metal_dispatches;
  out["mlx_recorded_dispatches"] = r.mlx_recorded_dispatches;
  out["python_crossings"] = r.python_crossings;
  out["top_decline_reason"] = std::string(r.top_decline_reason);
  return out;
}

nb::dict grid_plan_dict(const V3GridPlan& p) {
  nb::dict out;
  out["split_factor"] = p.split_factor;
  out["primary_grid"] = nb::make_tuple(p.primary_grid[0], p.primary_grid[1], p.primary_grid[2]);
  out["primary_group"] = nb::make_tuple(p.primary_group[0], p.primary_group[1], p.primary_group[2]);
  out["needs_reduce"] = p.needs_reduce;
  out["reduce_grid"] = nb::make_tuple(p.reduce_grid[0], p.reduce_grid[1], p.reduce_grid[2]);
  out["reduce_group"] = nb::make_tuple(p.reduce_group[0], p.reduce_group[1], p.reduce_group[2]);
  out["total_threadgroups"] = p.total_threadgroups;
  out["target_min_tgs"] = p.target_min_tgs;
  return out;
}

const mx::array* as_array(nb::handle handle);

V3DispatchStep parse_v3_dispatch_step(nb::dict d) {
  V3DispatchStep step;
  if (!d.contains("pso_key")) {
    throw nb::value_error("dispatch step requires 'pso_key'");
  }
  step.pso_key = nb::cast<std::string>(d["pso_key"]);
  if (d.contains("buffers")) {
    for (nb::handle item : nb::cast<nb::list>(d["buffers"])) {
      nb::tuple t = nb::cast<nb::tuple>(item);
      if (nb::len(t) < 2) {
        throw nb::value_error("buffer binding must be (index, array[, offset[, access_kind]])");
      }
      V3BufferBinding bb;
      bb.index = nb::cast<uint32_t>(t[0]);
      bb.array = *as_array(t[1]);
      bb.has_array = true;
      bb.offset = nb::len(t) > 2 ? nb::cast<uint64_t>(t[2]) : 0u;
      bb.access = nb::len(t) > 3
          ? static_cast<mtplx::v3_abi::AccessKind>(nb::cast<uint8_t>(t[3]))
          : mtplx::v3_abi::AccessKind::kReadWrite;
      step.buffers.push_back(std::move(bb));
    }
  }
  if (d.contains("inlines")) {
    for (nb::handle item : nb::cast<nb::list>(d["inlines"])) {
      nb::tuple t = nb::cast<nb::tuple>(item);
      if (nb::len(t) != 2) {
        throw nb::value_error("inline binding must be (index, bytes)");
      }
      V3InlineBinding inl;
      inl.index = nb::cast<uint32_t>(t[0]);
      nb::bytes raw = nb::cast<nb::bytes>(t[1]);
      const auto* ptr = reinterpret_cast<const uint8_t*>(raw.c_str());
      inl.bytes.assign(ptr, ptr + raw.size());
      step.inlines.push_back(std::move(inl));
    }
  }
  if (d.contains("tg_memory")) {
    for (nb::handle item : nb::cast<nb::list>(d["tg_memory"])) {
      nb::tuple t = nb::cast<nb::tuple>(item);
      if (nb::len(t) != 2) {
        throw nb::value_error("tg_memory binding must be (index, length)");
      }
      step.tg_memory.push_back(
          V3TgMemoryBinding{nb::cast<uint32_t>(t[0]), nb::cast<uint64_t>(t[1])});
    }
  }
  if (d.contains("grid")) {
    nb::tuple g = nb::cast<nb::tuple>(d["grid"]);
    if (nb::len(g) != 3) {
      throw nb::value_error("grid must be a 3-tuple");
    }
    step.grid[0] = nb::cast<uint64_t>(g[0]);
    step.grid[1] = nb::cast<uint64_t>(g[1]);
    step.grid[2] = nb::cast<uint64_t>(g[2]);
  }
  if (d.contains("group")) {
    nb::tuple tg = nb::cast<nb::tuple>(d["group"]);
    if (nb::len(tg) != 3) {
      throw nb::value_error("group must be a 3-tuple");
    }
    step.group[0] = nb::cast<uint32_t>(tg[0]);
    step.group[1] = nb::cast<uint32_t>(tg[1]);
    step.group[2] = nb::cast<uint32_t>(tg[2]);
  }
  if (d.contains("dispatch_threads")) {
    step.dispatch_threads = nb::cast<bool>(d["dispatch_threads"]);
  }
  if (d.contains("barrier_before")) {
    step.barrier_before = nb::cast<bool>(d["barrier_before"]);
  }
  return step;
}

const mx::array* as_array(nb::handle handle) {
  if (!nb::isinstance<mx::array>(handle)) {
    throw nb::type_error("expected an mlx.core.array");
  }
  return nb::inst_ptr<mx::array>(handle);
}

uint8_t pack_flags(const mx::array::Flags& flags) {
  return (uint8_t)((flags.contiguous ? 1 : 0) | (flags.row_contiguous ? 2 : 0) |
      (flags.col_contiguous ? 4 : 0));
}

template <typename Vec>
nb::tuple to_tuple(const Vec& values) {
  nb::list items;
  for (auto value : values) {
    items.append((int64_t)value);
  }
  return nb::tuple(items);
}

nb::tuple describe_one(const mx::array& array, PyHeld* held) {
  if (array.status() == mx::array::Status::unscheduled) {
    throw nb::value_error("describe: the array has not been evaluated");
  }
  const void* pointer = array.buffer().ptr();
  uint64_t length = 0;
  if (pointer != nullptr) {
    id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)const_cast<void*>(pointer);
    length = buffer.length;
    if (held != nullptr) {
      held->buffers.push_back(buffer);
    }
  }
  return nb::make_tuple(
      (uint64_t)(uintptr_t)pointer,
      (int64_t)array.offset(),
      to_tuple(array.shape()),
      dtype_name(array.dtype()),
      to_tuple(array.strides()),
      (uint64_t)array.data_size(),
      (int)pack_flags(array.flags()),
      (uint64_t)array.nbytes(),
      (int)array.itemsize(),
      length);
}

std::string os_version() {
  NSOperatingSystemVersion v;
  @autoreleasepool {  // a Python thread has none of its own
    v = NSProcessInfo.processInfo.operatingSystemVersion;
  }
  return std::to_string(v.majorVersion) + "." + std::to_string(v.minorVersion) + "." +
      std::to_string(v.patchVersion);
}

nb::dict stats_dict(const RunStats& stats, bool site_only = false) {
  nb::dict out;
  out["launches"] = stats.launches;
  out["command_buffers"] = stats.command_buffers;
  out["encode_ns"] = stats.encode_ns;
  out["gpu_ns"] = stats.gpu_ns;
  out["wall_ns"] = stats.wall_ns;
  out["cpu_ns"] = stats.cpu_ns;
  out["grown"] = stats.grown;
  out["grown_bytes"] = stats.grown_bytes;
  if (site_only) return out;
  out["wait_ns"] = stats.wait_ns;
  out["prepare_ns"] = stats.prepare_ns;
  out["outputs_ns"] = stats.outputs_ns;
  out["start_ns"] = stats.start_ns;
  out["notify_ns"] = stats.notify_ns;
  out["wake_ns"] = stats.wake_ns;
  out["binds"] = stats.binds;
  out["binds_skipped"] = stats.binds_skipped;
  out["passes"] = stats.passes;
  out["barriers"] = stats.barriers;
  out["mallocs_encode"] = stats.mallocs_encode;
  out["mallocs_total"] = stats.mallocs_total;
  return out;
}

nb::tuple dense_record(const dense::Decision& r, int depth) {
  nb::list tokens, alphas;
  for (int i = 0; i < depth; ++i) {
    tokens.append(r.drafts[i]);
    alphas.append(r.alphas[i]);
  }
  return nb::make_tuple(tokens, r.accepted, r.anchor, alphas, r.margin, r.top);
}

nb::dict export_trace(const Trace& trace, bool include_indirect) {
  nb::list steps;
  for (const TraceStep& step : trace.steps) {
    KernelInfo* kernel = kernel_for_pipeline(step.pso);
    const TraceSlot* by_index[kMaxSlots] = {};
    for (uint32_t k = 0; k < step.slots_len; ++k) {
      const TraceSlot& slot = trace.slots[step.slots_pos + k];
      by_index[slot.index] = &slot;
    }
    nb::list bindings;
    nb::list inline_bytes;
    nb::list missing;
    for (int index = 0; index < kMaxSlots; ++index) {
      const TraceSlot* slot = by_index[index];
      if (kernel->reflected) {
        if (kernel->kind[index] != 1) {
          continue;
        }
        if (slot == nullptr) {
          missing.append(index);
          continue;
        }
      } else if (slot == nullptr) {
        continue;
      }
      if (slot->kind == 1) {
        const char access[2] = {kernel->reflected ? kernel->access[index] : '?', 0};
        bindings.append(nb::make_tuple(index, slot->buffer, slot->offset, access));
      } else {
        inline_bytes.append(nb::make_tuple(
            index,
            nb::bytes((const char*)trace.bytes.data() + slot->bytes_pos, slot->bytes_len)));
      }
    }
    nb::list tg;
    for (uint32_t k = 0; k < step.tg_len; ++k) {
      const auto& entry = trace.tg_memory[step.tg_pos + k];
      if (!kernel->reflected || kernel->kind[entry.first] == 2) {
        tg.append(nb::make_tuple((int)entry.first, entry.second));
      }
    }
    std::string name = kernel->name.empty() ? "pipeline_" + std::to_string(kernel->handle) : kernel->name;
    nb::object indirect = nb::none();
    if (step.indirect_buffer >= 0) {
      indirect = nb::make_tuple(step.indirect_buffer, step.indirect_offset);
    }
    steps.append(nb::make_tuple(
        kernel->handle,
        name,
        kernel->reflected,
        kernel->problem,
        bindings,
        inline_bytes,
        tg,
        step.threads != 0,
        nb::make_tuple(step.grid[0], step.grid[1], step.grid[2]),
        nb::make_tuple(step.group[0], step.group[1], step.group[2]),
        step.barrier_before,
        step.mark >= 0 ? trace.marks[(size_t)step.mark] : std::string(),
        missing, indirect));
  }
  nb::list buffers;
  for (size_t b = 0; b < trace.buffers.size(); ++b) {
    const TraceBuffer& buffer = trace.buffers[b];
    nb::object snapshot = nb::none();
    if (buffer.has_snapshot) {
      snapshot = nb::bytes((const char*)buffer.snapshot.data(), buffer.snapshot.size());
    }
    buffers.append(nb::make_tuple(
        (int)b,
        (uint64_t)(uintptr_t)(__bridge void*)buffer.buffer,
        buffer.length,
        snapshot,
        buffer.changed));
  }
  nb::dict out;
  out["label"] = trace.label;
  out["steps"] = steps;
  out["buffers"] = buffers;
  out["mlx_encoders"] = trace.mlx_encoders;
  out["mlx_command_buffers"] = trace.mlx_command_buffers;
  // An older reader understands only direct grids. Make it decline this recording.
  out["unsupported"] = !include_indirect && trace.unsupported.empty() && trace.calls[kDispatchIndirect]
      ? std::string("indirect_dispatch_unsupported") : trace.unsupported;
  nb::dict calls;
  for (int k = 0; k < kCallCount; ++k) {
    calls[kCallNames[k]] = trace.calls[k];
  }
  out["calls"] = calls;
  return out;
}

// (name, buffers, steps, inputs, outputs) as plain Python data; see
// mtplx/engine/builder.py for the writer.
ProgramSpec parse_spec(nb::tuple spec) {
  ProgramSpec out;
  out.name = nb::cast<std::string>(spec[0]);
  for (nb::handle item : nb::cast<nb::list>(spec[1])) {
    nb::tuple t = nb::cast<nb::tuple>(item);
    BufferSpec buffer;
    int role = nb::cast<int>(t[0]);
    if (role < 0 || role > 5) {
      throw nb::value_error("seal: unknown buffer role");
    }
    buffer.role = (Role)role;
    buffer.nbytes = nb::cast<uint64_t>(t[1]);
    buffer.index = nb::cast<int>(t[2]);
    buffer.clobbered = nb::cast<bool>(t[3]);
    if (!t[4].is_none()) {
      nb::bytes data = nb::cast<nb::bytes>(t[4]);
      const auto* raw = (const uint8_t*)data.c_str();
      buffer.data.assign(raw, raw + data.size());
    }
    out.buffers.push_back(std::move(buffer));
  }
  for (nb::handle item : nb::cast<nb::list>(spec[2])) {
    nb::tuple t = nb::cast<nb::tuple>(item);
    StepSpec step;
    step.kernel = nb::cast<int>(t[0]);
    for (nb::handle b : nb::cast<nb::list>(t[1])) {
      nb::tuple bt = nb::cast<nb::tuple>(b);
      // A binding without the access flag is taken as one that can write.
      const bool can_write = nb::len(bt) > 3 ? nb::cast<bool>(bt[3]) : true;
      step.bindings.emplace_back(
          nb::cast<int>(bt[0]), nb::cast<int>(bt[1]), nb::cast<uint64_t>(bt[2]), can_write);
    }
    for (nb::handle b : nb::cast<nb::list>(t[2])) {
      nb::tuple bt = nb::cast<nb::tuple>(b);
      nb::bytes data = nb::cast<nb::bytes>(bt[1]);
      const auto* raw = (const uint8_t*)data.c_str();
      step.inline_bytes.emplace_back(
          nb::cast<int>(bt[0]), std::vector<uint8_t>(raw, raw + data.size()));
    }
    for (nb::handle b : nb::cast<nb::list>(t[3])) {
      nb::tuple bt = nb::cast<nb::tuple>(b);
      step.tg_memory.emplace_back(nb::cast<int>(bt[0]), nb::cast<uint64_t>(bt[1]));
    }
    step.threads = nb::cast<bool>(t[4]);
    nb::tuple grid = nb::cast<nb::tuple>(t[5]);
    nb::tuple group = nb::cast<nb::tuple>(t[6]);
    for (int k = 0; k < 3; ++k) {
      step.grid[k] = nb::cast<uint64_t>(grid[k]);
      step.group[k] = nb::cast<uint64_t>(group[k]);
    }
    step.barrier_before = nb::cast<bool>(t[7]);
    if (nb::len(t) > 8 && !t[8].is_none()) {
      nb::tuple address = nb::cast<nb::tuple>(t[8]);
      step.indirect_buffer = nb::cast<int>(address[0]);
      step.indirect_offset = nb::cast<uint64_t>(address[1]);
      if (step.indirect_buffer < 0) {
        throw nb::value_error("seal: invalid_indirect_grid");
      }
    }
    out.steps.push_back(std::move(step));
  }
  auto parse_array = [](nb::tuple t, bool is_output) {
    ArraySpec array;
    array.buffer = nb::cast<int>(t[0]);
    array.offset = nb::cast<int64_t>(t[1]);
    for (nb::handle dim : nb::cast<nb::tuple>(t[2])) {
      array.shape.push_back(nb::cast<int32_t>(dim));
    }
    std::string dtype = nb::cast<std::string>(t[3]);
    if (!dtype_from_name(dtype, &array.dtype)) {
      throw nb::value_error("seal: unknown dtype");
    }
    for (nb::handle stride : nb::cast<nb::tuple>(t[4])) {
      array.strides.push_back(nb::cast<int64_t>(stride));
    }
    array.data_size = nb::cast<uint64_t>(t[5]);
    array.flags = (uint8_t)nb::cast<int>(t[6]);
    if (is_output) {
      array.alias_input = nb::cast<int>(t[7]);
    } else if (nb::len(t) > 7) {
      array.pages = nb::cast<bool>(t[7]);
    }
    return array;
  };
  for (nb::handle item : nb::cast<nb::list>(spec[3])) {
    out.inputs.push_back(parse_array(nb::cast<nb::tuple>(item), false));
  }
  for (nb::handle item : nb::cast<nb::list>(spec[4])) {
    out.outputs.push_back(parse_array(nb::cast<nb::tuple>(item), true));
  }
  return out;
}

// The C++ test for a sole holder counts MLX's own handles.  Two Python names
// for one array object share a single handle, so Python's count is checked as
// well: an input the program writes into may be referenced by the list it was
// passed in, by what this call holds, and by `allowed` minus those.
bool python_holders_exceed(PyProgram& program, nb::handle sequence, Py_ssize_t allowed) {
  for (int index : program.program->clobbered_inputs) {
    PyObject* item = PySequence_Fast_GET_ITEM(sequence.ptr(), (Py_ssize_t)index);
    if (Py_REFCNT(item) > allowed) {
      return true;
    }
  }
  return false;
}

// Split MTP uses the same sealed programs and the same executor as step_round.
// Keep the live arrays rooted for both submissions. Only the cache and this
// private list may hold Python references to a bank the programs can write.
nb::object batch_mtp_step(
    PyEngine& self, nb::tuple first, nb::tuple last, nb::tuple context,
    nb::list draft_cache, nb::list target_cache, PyPleSsdTable& table, size_t ple_layer,
    const std::vector<int64_t>& mult, const std::vector<int64_t>& sizes,
    const std::vector<int64_t>& offsets, int eos, nb::tuple proposals, nb::tuple publish,
    nb::tuple extra_inputs = nb::tuple(), uint64_t active_mask = 0ull) {
  auto started = std::chrono::steady_clock::now();
  const bool copying = first.size() == 0;
  const bool ar_mode = copying && draft_cache.size() == 0;
  if ((!copying && first.size() != 6) || last.size() != 6 || context.size() != 4 ||
      publish.size() != 5 || ple_layer >= target_cache.size() ||
      (copying ? proposals.size() != 1 : proposals.size() && proposals.size() != 4))
    throw nb::value_error("Invalid MTP step arguments");
  auto bind = [&](nb::tuple spec) {
    auto& program = *nb::cast<PyProgram&>(spec[0]).program;
    if (program.engine != self.engine.get()) throw nb::value_error("MTP replay engine mismatch");
    RunOptions opts;
    opts.split = nb::cast<int>(spec[1]);
    opts.dispatch = nb::cast<int>(spec[2]);
    opts.barriers = nb::cast<int>(spec[3]);
    opts.min_run = nb::cast<int>(spec[4]);
    opts.encode_early = nb::cast<bool>(spec[5]);
    return std::pair{&program, opts};
  };
  auto [draft, dopt] = copying ? decltype(bind(first)){} : bind(first);
  auto [verify, vopt] = bind(last);
  nb::list leaves;
  size_t draft_leaves = 0;
  if (!ar_mode) {
    batch_mtp::feed(leaves, draft_cache);
    draft_leaves = leaves.size();
    if (draft_leaves != 4) throw nb::value_error("Invalid MTP draft bank count");
  }
  batch_mtp::feed(leaves, target_cache);
  // Passing the history itself from Python would count as a third holder
  // when the verifier recycles it. The private leaves list already roots it.
  auto ple = nb::cast<nb::list>(target_cache[ple_layer].attr("cache"));
  if (ple.size() != 4) throw nb::value_error("Invalid MTP history layout");
  const auto* prev = as_array(nb::handle(PyList_GET_ITEM(ple.ptr(), 3)));
  auto shared = [&](size_t j) {
    return j >= leaves.size() || Py_REFCNT(PyList_GET_ITEM(leaves.ptr(), j)) > 2;
  };
  // Only cache leaves can be donated from Python. The AR SSD verifier gets
  // three borrowed arguments (cursor, meta, draws), then its fresh SSD panel
  // (index 3) and target cache leaves (from index 4). The copy verifier gets
  // five borrowed arguments, then its fresh SSD panel (index 5) and all cache
  // leaves. Non-donated paged metadata trails target leaves and must never be
  // clobbered.
  if (draft) {
    for (int i : draft->clobbered_inputs) if (i < 3) return nb::none();
  }
  for (size_t i = 0; i < draft_leaves; ++i) if (shared(i)) return nb::none();
  const size_t target_count = leaves.size() - draft_leaves;
  const size_t target_start = ar_mode ? 4 : (copying ? 10 : 4 + draft->outputs.size());
  const size_t target_end = target_start + target_count;
  const int min_clobber = ar_mode ? 3 : (copying ? 5 : 3);
  for (int i : verify->clobbered_inputs) {
    if (i < min_clobber) return nb::none();
    if (size_t(i) >= target_end) return nb::none();
    if (size_t(i) >= target_start && shared(i - target_start + draft_leaves))
      return nb::none();
  }
  const mx::array* cursor_arr = as_array(context[0]);
  const mx::array* hidden_arr = ar_mode ? cursor_arr : as_array(context[1]);
  const mx::array* meta = as_array(context[2]);
  const mx::array* draws_arr = as_array(context[3]);
  batch_mtp::Inputs inputs{cursor_arr, hidden_arr, draws_arr};
  batch_mtp::Inputs target;
  target.reserve(target_count);
  const size_t target_input_cap = 3 + draft_leaves;
  for (nb::handle leaf : leaves)
    (inputs.size() < target_input_cap ? inputs : target).push_back(as_array(leaf));
  batch_mtp::Inputs extra;
  extra.reserve(extra_inputs.size());
  for (nb::handle item : extra_inputs) extra.push_back(as_array(item));
  uint64_t mask = 0ull;
  int limit = 0;
  const mx::array* copy = nullptr;
  std::vector<std::vector<int>> groups;
  if (copying) {
    copy = as_array(proposals[0]);
  } else if (proposals.size()) {
    mask = nb::cast<uint64_t>(proposals[0]);
    copy = as_array(proposals[1]);
    groups = nb::cast<std::vector<std::vector<int>>>(proposals[2]);
    limit = nb::cast<int>(proposals[3]);
  }
  // A draft head on pages reads its page table and its two tail pages too, the last three extras.
  const size_t head_pages = draft && batch_mtp::is_paged_entry(draft_cache[0]) ? 3 : 0;
  batch_mtp::Step step;
  {
    nb::gil_scoped_release release;
    std::vector<mx::array> pending;
    for (size_t k = 0; k < inputs.size(); ++k) {
      if (ar_mode && k == 1) continue;
      if (!inputs[k]->is_available()) pending.push_back(*inputs[k]);
    }
    for (auto* a : target) if (!a->is_available()) pending.push_back(*a);
    for (auto* a : extra) if (!a->is_available()) pending.push_back(*a);
    if (!meta->is_available()) pending.push_back(*meta);
    if (copy && !copy->is_available()) pending.push_back(*copy);
    if (!pending.empty()) mx::eval(std::move(pending));
    auto gather = [&](const mx::array& ids) {
      return batch_mtp::gather(*table.table, ids, *prev, mult, sizes, offsets, eos);
    };
    if (copying) {
      step = batch_mtp::replay_copy(*self.engine, *verify, vopt, inputs, *meta, target, *copy, gather, extra);
    } else {
      step = batch_mtp::replay(*self.engine, *draft, *verify, dopt, vopt, inputs, *meta, target,
          [&](std::vector<mx::array>& proposed) {
            if (copy) batch_mtp::overlay(proposed, mask, *copy, groups, limit);
            return gather(proposed[0]);
          }, extra, head_pages);
    }
  }
  auto& out = step.outputs;
  if (!step.reason.empty()) {
    return nb::make_tuple(step.reason, step.drafted ? stats_dict(step.draft, true) : nb::dict(),
                          nb::dict(), step.bridge_ns, std::move(out));
  }
  auto move_leaf = [&](int i) { return nb::cast(std::move(out.at(i))); };
  int end = ar_mode ? 4 : batch_mtp::install_leaves(4, draft_cache, move_leaf);
  if (batch_mtp::install_leaves(end, target_cache, move_leaf) != int(out.size()))
    throw nb::value_error("Invalid MTP verify bank count");
  auto slots = nb::cast<nb::tuple>(publish[1]);
  const uint64_t n_slots = std::max<uint64_t>(1, uint64_t(slots.size()));
  auto share = [&](uint64_t ns) -> int64_t { return int64_t((ns + n_slots / 2) / n_slots); };
  auto stages = nb::cast<nb::dict>(publish[4]);
  if (ar_mode) {
    stages["ar_replay"] = 1;
    stages["verify_replay"] = 1;
    stages["commit_replay"] = 1;
    stages["ssd_ar_step"] = 1;
    stages["ssd_ar_bridge_ns"] = int64_t(step.bridge_ns);
  } else {
    stages[copying ? "copy_rounds" : "draft_replay"] = 1;
    stages["verify_replay"] = 1;
    stages["commit_replay"] = 1;
    stages[copying ? "ssd_copy_step" : "ssd_pair"] = 1;
    stages[copying ? "ssd_copy_bridge_ns" : "ssd_bridge_ns"] = int64_t(step.bridge_ns);
  }
  const uint64_t step_ns = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now() - started).count());
  if (ar_mode) {
    stages["ssd_ar_step_ns"] = int64_t(step_ns);
    stages["ssd_ar_verify_ns"] = int64_t(step.verify.wall_ns);
    stages["ssd_encode_ns"] = int64_t(step.verify.encode_ns);
    stages["ssd_wait_ns"] = int64_t(step.verify.wait_ns);
  } else if (!copying) {
    stages["ssd_pair_ns"] = int64_t(step_ns);
    stages["ssd_draft_ns"] = int64_t(step.draft.wall_ns);
    stages["ssd_verify_ns"] = int64_t(step.verify.wall_ns);
    stages["ssd_encode_ns"] = int64_t(step.draft.encode_ns + step.verify.encode_ns);
    stages["ssd_wait_ns"] = int64_t(step.draft.wait_ns + step.verify.wait_ns);
    stages["draft_share_ns"] = share(step.draft.wall_ns);
  } else {
    stages["ssd_copy_step_ns"] = int64_t(step_ns);
    stages["ssd_copy_verify_ns"] = int64_t(step.verify.wall_ns);
    stages["ssd_encode_ns"] = int64_t(step.verify.encode_ns);
    stages["ssd_wait_ns"] = int64_t(step.verify.wait_ns);
  }
  stages["verify_share_ns"] = share(step.verify.wall_ns);
  stages["bridge_share_ns"] = share(step.bridge_ns);
  stages["step_share_ns"] = share(step_ns);
  auto delivered = batch_mtp::publish(nb::cast<nb::tuple>(publish[0]),
      slots, target_cache, draft_cache, out[0], out[2], out[3],
      publish[2], nb::cast<nb::tuple>(publish[3]), stages, mask, active_mask);
  return nb::make_tuple("", step.drafted ? stats_dict(step.draft, true) : nb::dict(),
                        stats_dict(step.verify, true), step.bridge_ns,
                        nb::make_tuple(move_leaf(1), move_leaf(2), delivered));
}

// ------------------------------------------------ MLX's buffer protocol
//
// numpy and memoryview read an mlx.core.array on the host through its buffer
// slot, and MLX's slot evaluates the array first.  When that evaluation
// throws (a tracer read inside mx.compile, an allocation MLX refuses), the
// C++ exception leaves the slot.  CPython calls the slot from C, so the
// exception unwinds through the interpreter's own C frames without any of
// their cleanup.  With no C++ handler above, the process aborts.  Under a
// nanobind call that does catch it (a compiled function being traced), the
// Python frames in between are never popped: the thread's current frame and
// data-stack top still point at frames whose memory is then reused, and the
// heap is corrupted from there (the SIGSEGV in the garbage collector and
// SIGBUS past a data-stack chunk that ended full pytest runs on 20 November).
//
// This wrapper is the C boundary MLX's slot does not have: the exception
// becomes the Python error nanobind raises for it, and the slot fails with -1
// as the buffer protocol requires.  numpy then reads the array through
// __array__, a nanobind method, which raises the same error cleanly.
getbufferproc g_mlx_getbuffer = nullptr;

PyObject* builtin_error_type(nb::exception_type type) {
  switch (type) {
    case nb::exception_type::stop_iteration: return PyExc_StopIteration;
    case nb::exception_type::index_error: return PyExc_IndexError;
    case nb::exception_type::key_error: return PyExc_KeyError;
    case nb::exception_type::value_error: return PyExc_ValueError;
    case nb::exception_type::type_error: return PyExc_TypeError;
    case nb::exception_type::buffer_error: return PyExc_BufferError;
    case nb::exception_type::import_error: return PyExc_ImportError;
    case nb::exception_type::attribute_error: return PyExc_AttributeError;
    default: return PyExc_RuntimeError;
  }
}

int guarded_getbuffer(PyObject* obj, Py_buffer* view, int flags) noexcept {
  try {
    return g_mlx_getbuffer(obj, view, flags);
  } catch (nb::python_error& error) {
    error.restore();
  } catch (const nb::builtin_exception& error) {
    PyErr_SetString(builtin_error_type(error.type()), error.what());
  } catch (const std::bad_alloc& error) {
    PyErr_SetString(PyExc_MemoryError, error.what());
  } catch (const std::domain_error& error) {
    PyErr_SetString(PyExc_ValueError, error.what());
  } catch (const std::invalid_argument& error) {
    PyErr_SetString(PyExc_ValueError, error.what());
  } catch (const std::length_error& error) {
    PyErr_SetString(PyExc_ValueError, error.what());
  } catch (const std::out_of_range& error) {
    PyErr_SetString(PyExc_IndexError, error.what());
  } catch (const std::range_error& error) {
    PyErr_SetString(PyExc_ValueError, error.what());
  } catch (const std::overflow_error& error) {
    PyErr_SetString(PyExc_OverflowError, error.what());
  } catch (const std::exception& error) {
    PyErr_SetString(PyExc_RuntimeError, error.what());
  } catch (...) {
    PyErr_SetString(PyExc_SystemError, "mlx.core.array buffer: an exception of unknown type");
  }
  // MLX fills the view only after everything that can throw; a failed slot
  // hands back no object.
  view->obj = nullptr;
  return -1;
}

// Puts the boundary on mlx.core.array and on any Python subclass of it made
// before this module loaded (a subclass copies its base's slot when made).
// "" once installed (also when it already was), otherwise why it is not.
std::string guard_mlx_buffer_protocol() {
  nb::handle type = nb::type<mx::array>();
  if (!type.is_valid()) {
    return "mlx_array_type_not_found";
  }
  PyBufferProcs* procs = ((PyTypeObject*)type.ptr())->tp_as_buffer;
  if (procs == nullptr || procs->bf_getbuffer == nullptr) {
    return "no_buffer_slot";
  }
  if (procs->bf_getbuffer == &guarded_getbuffer) {
    return "";
  }
  const getbufferproc original = procs->bf_getbuffer;
  // Every type that carries MLX's slot, found before anything changes and
  // held until the slots are replaced.
  std::vector<nb::object> types;
  try {
    types.push_back(nb::borrow(type));
    for (size_t next = 0; next < types.size(); ++next) {
      for (nb::handle sub : types[next].attr("__subclasses__")()) {
        types.push_back(nb::borrow(sub));
      }
    }
  } catch (nb::python_error& error) {
    return std::string("subclasses_unreadable: ") + error.what();
  }
  g_mlx_getbuffer = original;
  for (const nb::object& each : types) {
    PyBufferProcs* slot = ((PyTypeObject*)each.ptr())->tp_as_buffer;
    if (slot != nullptr && slot->bf_getbuffer == original) {
      slot->bf_getbuffer = &guarded_getbuffer;
    }
  }
  return "";
}

std::string g_self_check_result;
bool g_self_check_done = false;

std::string self_check() {
  if (!g_self_check_done) {
    Engine probe;
    g_self_check_result = probe.init();
    g_self_check_done = true;
  }
  return g_self_check_result;
}

// Two copies of libmlx in one process would give this module its own MLX,
// with its own allocator and its own idea of an array.
int count_loaded_mlx_images() {
  int count = 0;
  const uint32_t n = _dyld_image_count();
  for (uint32_t i = 0; i < n; ++i) {
    const char* name = _dyld_get_image_name(i);
    if (name == nullptr) {
      continue;
    }
    const char* leaf = strrchr(name, '/');
    leaf = leaf ? leaf + 1 : name;
    if (strcmp(leaf, "libmlx.dylib") == 0) {
      ++count;
    }
  }
  return count;
}

}  // namespace

NB_MODULE(_engine, m) {
  bind_copy_lane(m);
  m.doc() = "MTPLX native executor: records MLX's Metal launches and replays them";
  m.attr("NATIVE_API") = kNativeApi;
  m.attr("SUPPORTS_INDIRECT_DISPATCH") = true;
  // An output buffer given bytes in the program spec starts every run with them.
  m.attr("SUPPORTS_OUTPUT_SEEDS") = true;
  m.attr("SUPPORTS_COMMIT_KV_PAIR") = true;
  m.attr("SUPPORTS_LAUNCH_ATOMIC") = true;
  m.attr("SUPPORTS_STEP_ROUND") = true;
  m.attr("SUPPORTS_V3_ROUND_ENGINE") = true;
  m.attr("SUPPORTS_V3_METAL_REGISTRY") = true;
  m.attr("SUPPORTS_V3_TREE_COMMIT") = true;
  m.attr("SUPPORTS_PLE_SSD_TABLE") = true;
  m.attr("V3_ABI_VERSION") = mtplx::v3_abi::kAbiVersion;
  {
    nb::dict abi_sizes;
    abi_sizes["ExecutionProfileABI"] = sizeof(mtplx::v3_abi::ExecutionProfileABI);
    abi_sizes["RoundSlotInputABI"] = sizeof(mtplx::v3_abi::RoundSlotInputABI);
    abi_sizes["BufferExtentABI"] = sizeof(mtplx::v3_abi::BufferExtentABI);
    abi_sizes["DispatchFlightABI"] = sizeof(mtplx::v3_abi::DispatchFlightABI);
    abi_sizes["DecisionCommitABI"] = sizeof(mtplx::v3_abi::DecisionCommitABI);
    abi_sizes["StorageAdmissionABI"] = sizeof(mtplx::v3_abi::StorageAdmissionABI);
    abi_sizes["RuntimeReceiptABI"] = sizeof(mtplx::v3_abi::RuntimeReceiptABI);
    m.attr("V3_ABI_SIZES") = abi_sizes;
  }
  m.attr("__version__") = MTPLX_ENGINE_VERSION;
  m.attr("BUILT_AGAINST_MLX") = MTPLX_ENGINE_MLX_VERSION;
  m.attr("BUILT_AGAINST_NANOBIND") = MTPLX_ENGINE_NANOBIND_VERSION;
  m.attr("SNAPSHOT_BYTES") = (uint64_t)kSnapshotBytes;
  // The boundary is for the test suite, where tracer reads fail on purpose
  // (see guarded_getbuffer).  A serving process keeps MLX's own slot: the
  // module installs it when it loads only with MTPLX_MLX_BUFFER_GUARD=1 (the
  // suite's conftest sets it), and install_mlx_buffer_guard() installs it on
  // request.  MLX_BUFFER_GUARD says which: "installed", "off", or why it is
  // unavailable.
  const char* guard_env = std::getenv("MTPLX_MLX_BUFFER_GUARD");
  if (guard_env != nullptr && std::string(guard_env) == "1") {
    const std::string buffer_guard = guard_mlx_buffer_protocol();
    m.attr("MLX_BUFFER_GUARD") =
        buffer_guard.empty() ? std::string("installed") : "unavailable: " + buffer_guard;
  } else {
    m.attr("MLX_BUFFER_GUARD") = std::string("off");
  }
  // "installed" (also when it already was), or why it is unavailable.
  // MLX_BUFFER_GUARD keeps the state the module loaded with.
  m.def("install_mlx_buffer_guard", []() {
    const std::string buffer_guard = guard_mlx_buffer_protocol();
    return buffer_guard.empty() ? std::string("installed") : "unavailable: " + buffer_guard;
  });

  m.def("self_check", []() {
    int images = count_loaded_mlx_images();
    if (images != 1) {
      return std::string("libmlx_images_loaded=") + std::to_string(images);
    }
    return self_check();
  });
  // MLX's command-buffer limits as (ops, mb, settable).  A positive argument
  // replaces that limit when their place in MLX's device object was proven
  // (engine/limits.mm); otherwise nothing changes and settable is False.
  m.def(
      "command_buffer_limits",
      [](int ops, int mb) {
        int now_ops = 0;
        int now_mb = 0;
        const bool settable = command_buffer_limits(&now_ops, &now_mb, ops, mb);
        return nb::make_tuple(now_ops, now_mb, settable);
      },
      "ops"_a = 0,
      "mb"_a = 0);
  // Kernels unevaluated arrays will ask for, built on several threads (engine/side_by_side.mm).
  m.def("build_side_by_side", &build_side_by_side, "outputs"_a, "wait_s"_a = 0.0,
        nb::call_guard<nb::gil_scoped_release>());
  m.def("side_by_side_done", &side_by_side_done, "wait_s"_a = 0.0, nb::call_guard<nb::gil_scoped_release>());
  m.def("side_by_side_count", [] {
    const SideBySide count = side_by_side_count();
    nb::dict out;
    out["asked"] = count.asked;
    out["built"] = count.built;
    out["refused"] = count.refused;
    out["met"] = count.met;
    out["waiting"] = count.waiting;
    out["new_to_mac"] = count.new_to_mac;
    return out;
  });
  // Made of a trace's outputs, kept by the traced function (engine/traced_graph.h).
  nb::class_<TracedGraph>(m, "TracedGraph")
      .def(nb::init<std::vector<mx::array>>(), "outputs"_a)
      .def("__len__", &TracedGraph::size);
  // Fails with a TypeError when this module and mlx.core do not share types.
  m.def("abi_probe", [](const mx::array& a) { return (int64_t)a.size(); }, "a"_a);
  m.attr("BATCH_MTP_MAX_BATCH") = batch_mtp::kMaxBatch;
  m.def("batch_mtp_prepare", &batch_mtp::prepare, "states"_a, "slots"_a, "depth"_a,
        "target"_a, "draft"_a, "carried"_a.none(), "bucket_n"_a = 0, "pad_offset_stride"_a = 0);
  m.def("batch_mtp_feed", &batch_mtp::feed);
  m.def("batch_mtp_install", &batch_mtp::install);
  m.def("batch_mtp_publish", &batch_mtp::publish, "states"_a, "slots"_a, "target"_a,
        "draft"_a, "packet"_a, "hidden"_a, "logits"_a, "result_type"_a,
        "reasons"_a, "stages"_a, "mixed_mask"_a = uint64_t(0), "active_mask"_a = uint64_t(0));
  nb::class_<batch_mtp::PromptIndex>(m, "BatchMtpPromptIndex")
      .def(nb::init<nb::tuple>())
      .def("block", &batch_mtp::PromptIndex::block);
  m.def("batch_mtp_copy", &batch_mtp::copy_proposals, "states"_a, "slots"_a, "depth"_a,
        "limit"_a, "shadow"_a, "mixed"_a = false);
  m.def("batch_mtp_overlay", [](std::vector<mx::array> draft, uint64_t mask, const mx::array& copy,
                                const std::vector<std::vector<int>>& groups, int limit) {
    batch_mtp::overlay(draft, mask, copy, groups, limit);
    draft.erase(draft.end() - 4, draft.end());
    return draft;
  });
  m.def("batch_mtp_gather", [](PyPleSsdTable& table, const mx::array& ids,
                                const mx::array& prev, const std::vector<int64_t>& mult,
                                const std::vector<int64_t>& sizes,
                                const std::vector<int64_t>& offsets, int eos) {
    nb::gil_scoped_release release;
    return batch_mtp::gather(*table.table, ids, prev, mult, sizes, offsets, eos);
  });
  m.def("write_history_rows", &write_history_rows, "history"_a, "rows"_a, "offset"_a);
  // mx.clear_cache keeps Python's lock while gigabytes go back to macOS (26 ms for 1.6 GB), and
  // no thread can send a client anything meanwhile. This one lets them.
  m.def("clear_cache", &mx::clear_cache, nb::call_guard<nb::gil_scoped_release>());
  const auto arrays = [](nb::handle given) {
    std::vector<mx::array> out;
    for (nb::handle a : given) {
      out.push_back(*as_array(a));
    }
    return out;
  };
  nb::class_<PyExpertLater>(m, "ExpertLater")
      .def("__init__", [](PyExpertLater* self) {
        new (self) PyExpertLater{std::make_shared<LaterValue>()};
      })
      // Shaped like `like`; `set` gives it its value before it is evaluated.
      .def("array", [](PyExpertLater& self, nb::handle like) {
        return expert_later(self.later, as_array(like)->shape(), as_array(like)->dtype());
      })
      .def("set", [](PyExpertLater& self, nb::handle value) { self.later->value = *as_array(value); });
  nb::class_<PyExpertBank>(m, "ExpertBank")
      .def(
          "__init__",
          [arrays](PyExpertBank* self, int layers, int experts, std::vector<uint64_t> part_bytes,
             std::vector<int> array_of, std::vector<std::string> files, std::vector<int32_t> file_of,
             std::vector<int64_t> offset_of, nb::list slots, int outputs, int channels,
             bool uncached, float keep, int row_picks, int named, bool awake) {
            ExpertBank::Spec spec{layers, experts, std::move(part_bytes), std::move(array_of), std::move(files),
                                  std::move(file_of), std::move(offset_of), outputs, channels,
                                  uncached, keep, row_picks, named, awake};
            new (self) PyExpertBank{ExpertBank::open(std::move(spec), arrays(slots))};
          },
          "layers"_a, "experts"_a, "part_bytes"_a, "array_of"_a, "files"_a, "file_of"_a, "offset_of"_a, "slots"_a,
          "outputs"_a, "channels"_a, "uncached"_a, "keep"_a,
          "row_picks"_a, "named"_a, "awake"_a = false)
      .def_prop_ro("mailbox", [](PyExpertBank& self) { return self.bank->mailbox(); })
      .def("ask", [arrays](PyExpertBank& self, int layer, nb::handle jobs, nb::handle picks,
                           nb::handle guess, nb::args after) {
        return expert_ask(self.bank, layer, *as_array(jobs), *as_array(picks), *as_array(guess), arrays(after));
      })
      .def("take", [arrays](PyExpertBank& self, int layer, nb::handle asked, nb::args after) {
        return expert_take(self.bank, layer, *as_array(asked), arrays(after));
      })
      .def("load", [](PyExpertBank& self, int layer, std::vector<int32_t> wanted,
                      std::vector<float> weight, std::vector<int32_t> busy) {
        nb::gil_scoped_release release;
        return self.bank->load(layer, wanted, weight, busy);
      })
      .def("note", [](PyExpertBank& self, int layer, std::vector<int32_t> experts,
                      std::vector<float> weight, int turns) {
        nb::gil_scoped_release release;
        return self.bank->note(layer, experts, weight, turns);
      })
      .def("fetch", [](PyExpertBank& self, int layer, std::vector<int32_t> experts,
                       std::vector<int32_t> to, bool staged) {
        self.bank->fetch(layer, experts, to, staged);
      })
      .def("await_", [](PyExpertBank& self, int layer, std::vector<int32_t> experts) {
        nb::gil_scoped_release release;
        self.bank->await(layer, experts);
      })
      .def("rehearse", [](PyExpertBank& self, bool on) {
        nb::gil_scoped_release release;
        self.bank->rehearse(on);
      })
      // Whether the GPU is through with an array that was sent to it.
      .def("done", [](PyExpertBank&, nb::handle array) { return as_array(array)->is_available(); })
      .def("resident", [](PyExpertBank& self, int layer) { return self.bank->resident(layer); })
      .def("error", [](PyExpertBank& self) { return self.bank->error(); })
      .def("stats", [](PyExpertBank& self) {
        const ExpertStats s = self.bank->stats();
        nb::dict d;
        d["turns"] = s.turns;
        d["picks"] = s.picks;
        d["misses"] = s.misses;
        d["late_turns"] = s.late;
        d["ordered_early"] = s.early;
        d["ordered_early_right"] = s.early_right;
        d["ordered_early_dropped"] = s.early_dropped;
        d["bytes_read"] = s.bytes;
        d["serve_s"] = s.serve_ns * 1e-9;
        d["gpu_waited_s"] = s.waited_ns * 1e-9;
        d["prefill_misses"] = s.bulk_misses;
        d["prefill_waited_s"] = s.bulk_waited_ns * 1e-9;
        return d;
      });
  m.def(
      "mmap_safetensors_buffer",
      [](const std::string& path, uint64_t byte_offset, uint64_t byte_len) -> nb::object {
        std::optional<MmapZeroCopyBuffer> res;
        {
          nb::gil_scoped_release release;
          res = mmap_file_region_zero_copy(path, byte_offset, byte_len);
        }
        if (!res.has_value()) {
          return nb::none();
        }
        return nb::make_tuple(nb::cast(std::move(res->array)), nb::int_(res->head_pad));
      },
      "path"_a,
      "byte_offset"_a,
      "byte_len"_a);
  m.def(
      "commit_kv_pair",
      [](const mx::array& keys,
         const mx::array& values,
         const mx::array& new_k,
         const mx::array& new_v,
         const mx::array& base_idx,
         const mx::array& kept,
         const mx::array& max_keep,
         bool is_ring) {
        auto pair = commit_kv_pair(keys, values, new_k, new_v, base_idx, kept, max_keep, is_ring);
        return nb::make_tuple(nb::cast(std::move(pair.first)), nb::cast(std::move(pair.second)));
      },
      "keys"_a,
      "values"_a,
      "new_k"_a,
      "new_v"_a,
      "base_idx"_a,
      "kept"_a,
      "max_keep"_a,
      "is_ring"_a);
  m.def(
      "launch_atomic",
      [](const std::string& kernel_name,
         const std::string& source,
         nb::list inputs,
         nb::list output_shapes,
         nb::list output_dtypes,
         nb::list scratch_bytes,
         uint32_t counter_uints,
         nb::tuple grid_t,
         nb::tuple group_t,
         bool dispatch_threads,
         bool pass_meta) {
        std::vector<mx::array> in_vec;
        in_vec.reserve(nb::len(inputs));
        for (nb::handle item : inputs) {
          in_vec.push_back(*as_array(item));
        }
        std::vector<mx::Shape> shapes;
        shapes.reserve(nb::len(output_shapes));
        for (nb::handle sh : output_shapes) {
          mx::Shape s;
          for (nb::handle d : nb::cast<nb::tuple>(sh)) {
            s.push_back(nb::cast<int32_t>(d));
          }
          shapes.push_back(std::move(s));
        }
        std::vector<mx::Dtype> dtypes;
        dtypes.reserve(nb::len(output_dtypes));
        for (nb::handle dt : output_dtypes) {
          mx::Dtype parsed = mx::float32;
          std::string name;
          if (nb::isinstance<nb::str>(dt)) {
            name = nb::cast<std::string>(dt);
          } else {
            name = nb::cast<std::string>(nb::str(dt));
            const size_t dot = name.rfind('.');
            if (dot != std::string::npos) {
              name = name.substr(dot + 1);
            }
          }
          if (!dtype_from_name(name, &parsed)) {
            throw nb::value_error(("launch_atomic: unknown dtype " + name).c_str());
          }
          dtypes.push_back(parsed);
        }
        std::vector<uint64_t> scratch;
        scratch.reserve(nb::len(scratch_bytes));
        for (nb::handle sb : scratch_bytes) {
          scratch.push_back(nb::cast<uint64_t>(sb));
        }
        if (nb::len(grid_t) != 3 || nb::len(group_t) != 3) {
          throw nb::value_error("launch_atomic: grid and group must be 3-tuples");
        }
        uint64_t grid[3] = {
            nb::cast<uint64_t>(grid_t[0]),
            nb::cast<uint64_t>(grid_t[1]),
            nb::cast<uint64_t>(grid_t[2]),
        };
        uint64_t group[3] = {
            nb::cast<uint64_t>(group_t[0]),
            nb::cast<uint64_t>(group_t[1]),
            nb::cast<uint64_t>(group_t[2]),
        };
        auto outs = launch_atomic(
            kernel_name, source, in_vec, shapes, dtypes, scratch, counter_uints, grid, group,
            dispatch_threads, pass_meta);
        nb::list result;
        for (mx::array& out : outs) {
          result.append(nb::cast(std::move(out)));
        }
        return result;
      },
      "kernel_name"_a,
      "source"_a,
      "inputs"_a,
      "output_shapes"_a,
      "output_dtypes"_a,
      "scratch_bytes"_a,
      "counter_uints"_a,
      "grid"_a,
      "group"_a,
      "dispatch_threads"_a = false,
      "pass_meta"_a = false);
  // Zero-NumPy unified-memory packet decoder: works on both CPU and Metal buffers.
  m.def(
      "read_packet_fast",
      [](nb::handle packet_h, int rows) {
        if (rows < 1) {
          throw nb::value_error("read_packet_fast: rows must be >= 1");
        }
        mx::array arr = *as_array(packet_h);
        if (arr.dtype().val() != mx::int32.val()) {
          throw nb::value_error("read_packet_fast: packet must be int32");
        }
        if (!arr.is_available()) {
          nb::gil_scoped_release release;
          mx::eval(arr);
        }
        if (!arr.flags().row_contiguous) {
          arr = mx::contiguous(arr);
          nb::gil_scoped_release release;
          mx::eval(arr);
        }
        const size_t need = (size_t)(2 + rows + (rows - 1));
        if (arr.data_size() < need) {
          throw nb::value_error("read_packet_fast: packet shorter than expected");
        }
        const auto* raw = static_cast<const uint8_t*>(
                              mx::allocator::Buffer(const_cast<void*>(arr.buffer().ptr())).raw_ptr()) +
            arr.offset();
        const auto* vals = reinterpret_cast<const int32_t*>(raw);
        const int32_t n = vals[0];
        const int32_t status = vals[1];
        const int32_t tok_count = std::min<int32_t>(std::max<int32_t>(n + 1, 0), rows);
        nb::list tokens;
        for (int32_t i = 0; i < tok_count; ++i) {
          tokens.append(vals[2 + i]);
        }
        nb::list probs;
        const int32_t k = rows - 1;
        for (int32_t i = 0; i < k; ++i) {
          float p = 0.0f;
          std::memcpy(&p, vals + 2 + rows + i, sizeof(float));
          probs.append((double)p);
        }
        return nb::make_tuple(n, status, tokens, probs);
      },
      "packet"_a,
      "rows"_a);
  m.def(
      "read_u32_pair",
      [](nb::handle arr_h) {
        mx::array arr = *as_array(arr_h);
        if (arr.dtype().val() != mx::uint32.val() && arr.dtype().val() != mx::int32.val()) {
          throw nb::value_error("read_u32_pair: expected uint32 or int32 array");
        }
        if (!arr.is_available()) {
          nb::gil_scoped_release release;
          mx::eval(arr);
        }
        if (!arr.flags().row_contiguous) {
          arr = mx::contiguous(arr);
          nb::gil_scoped_release release;
          mx::eval(arr);
        }
        if (arr.data_size() < 2) {
          throw nb::value_error("read_u32_pair: array shorter than 2 elements");
        }
        const auto* raw = static_cast<const uint8_t*>(
                              mx::allocator::Buffer(const_cast<void*>(arr.buffer().ptr())).raw_ptr()) +
            arr.offset();
        uint32_t pair[2] = {0, 0};
        std::memcpy(pair, raw, sizeof(pair));
        return nb::make_tuple(pair[0], pair[1]);
      },
      "array"_a);
  // In-place update of a sole-owned evaluated 32-bit scalar/vector buffer (avoids
  // allocating fresh mx.array + mx.eval for round metadata between native replays).
  m.def(
      "write_scalar_inplace",
      [](nb::handle target_h, nb::sequence values) {
        const mx::array* arr = as_array(target_h);
        if (arr->status() != mx::array::Status::available || !arr->is_donatable() ||
            !arr->flags().row_contiguous || arr->buffer().ptr() == nullptr) {
          return false;
        }
        const bool is_u32 = arr->dtype().val() == mx::uint32.val();
        const bool is_i32 = arr->dtype().val() == mx::int32.val();
        if (!is_u32 && !is_i32) {
          return false;
        }
        const size_t n = nb::len(values);
        if (n != arr->data_size()) {
          return false;
        }
        if (!wait_for_mlx(0)) {
          return false;
        }
        uint8_t* dst = static_cast<uint8_t*>(
            mx::allocator::Buffer(const_cast<void*>(arr->buffer().ptr())).raw_ptr()) +
            arr->offset();
        if (is_u32) {
          auto* out = reinterpret_cast<uint32_t*>(dst);
          for (size_t i = 0; i < n; ++i) {
            out[i] = nb::cast<uint32_t>(values[i]);
          }
        } else {
          auto* out = reinterpret_cast<int32_t*>(dst);
          for (size_t i = 0; i < n; ++i) {
            out[i] = nb::cast<int32_t>(values[i]);
          }
        }
        return true;
      },
      "target"_a,
      "values"_a);
  // Several streams' rows of one shared panel into their own histories, one launch (at most 8):
  // plan holds one (offset, start, count, ring) tuple a history.
  m.def(
      "write_history_rows_many",
      [](nb::list histories, nb::handle panel, nb::list plan) {
        std::vector<mx::array> banks;
        for (nb::handle h : histories) banks.push_back(*as_array(h));
        std::vector<std::array<uint32_t, 4>> rows;
        for (nb::handle item : plan) {
          nb::tuple t = nb::cast<nb::tuple>(item);
          if (t.size() != 4) throw nb::value_error("a plan row is (offset, start, count, ring)");
          rows.push_back({nb::cast<uint32_t>(t[0]), nb::cast<uint32_t>(t[1]), nb::cast<uint32_t>(t[2]),
                          nb::cast<uint32_t>(t[3])});
        }
        nb::list out;
        for (auto& a : write_history_rows_many(banks, *as_array(panel), rows)) out.append(nb::cast(std::move(a)));
        return out;
      },
      "histories"_a, "panel"_a, "plan"_a);
  // Makes `target` (an existing array object) be `source`, in place.
  m.def(
      "overwrite_descriptor",
      [](nb::handle target, nb::handle source) {
        mx::array* dst = const_cast<mx::array*>(as_array(target));
        dst->overwrite_descriptor(*as_array(source));
      },
      "target"_a,
      "source"_a);
  m.def("is_donatable", [](nb::handle a) { return as_array(a)->is_donatable(); }, "a"_a);
  // (holders of the array's data, MLX's own verdict, Python references)
  m.def(
      "holders",
      [](nb::handle a) {
        const mx::array* array = as_array(a);
        long data = array->status() == mx::array::Status::unscheduled
            ? 0
            : array->data_shared_ptr().use_count();
        return nb::make_tuple(data, array->is_donatable(), (long)Py_REFCNT(a.ptr()));
      },
      "a"_a);
  m.def("alloc_probe", [](bool on) { return alloc_probe_enable(on); }, "on"_a);
  m.def("hooks_installed", []() { return hooks_installed(); });
  m.def("kernel_count", []() { return kernel_count(); });
  m.def("pipelines_seen", []() { return pipelines_seen(); });
  m.def("own_queue_count", []() { return own_queue_count(); });
  m.def("external_in_flight_count", []() { return external_in_flight_count(); });
  m.def("kernel", [](int kernel_id) -> nb::object {
    KernelInfo* kernel = kernel_by_id(kernel_id);
    if (kernel == nullptr) {
      return nb::none();
    }
    nb::list args;
    for (int index = 0; index < kMaxSlots; ++index) {
      if (kernel->kind[index] == 1) {
        const char access[2] = {kernel->access[index], 0};
        args.append(nb::make_tuple(index, "buffer", access));
      } else if (kernel->kind[index] == 2) {
        args.append(nb::make_tuple(index, "threadgroup", ""));
      }
    }
    nb::dict out;
    out["id"] = kernel->handle;
    out["name"] = kernel->name;
    out["reflected"] = kernel->reflected;
    out["problem"] = kernel->problem;
    out["arguments"] = args;
    return out;
  });

  nb::class_<PyHeld>(m, "Held");

  nb::class_<PyTrace>(m, "Trace")
      .def("export", [](PyTrace& self, bool include_indirect) {
        return export_trace(*self.trace, include_indirect);
      }, "include_indirect"_a = false)
      .def("launches", [](PyTrace& self) { return self.trace->steps.size(); })
      .def(
          "read_buffer",
          [](PyTrace& self, int buffer_id, uint64_t limit) -> nb::object {
            if (buffer_id < 0 || (size_t)buffer_id >= self.trace->buffers.size()) {
              throw nb::index_error("read_buffer: unknown buffer");
            }
            const TraceBuffer& buffer = self.trace->buffers[(size_t)buffer_id];
            if (buffer.length > limit || !host_readable(buffer.buffer) ||
                buffer.buffer.contents == nullptr) {
              return nb::none();
            }
            return nb::bytes((const char*)buffer.buffer.contents, buffer.length);
          },
          "buffer_id"_a,
          "limit"_a);

  nb::class_<PyProgram>(m, "Program")
      .def_prop_ro("name", [](PyProgram& self) { return self.program->name; })
      .def_prop_ro("launches", [](PyProgram& self) { return self.program->steps.size(); })
      .def_prop_ro("runs", [](PyProgram& self) { return self.program->runs; })
      .def_prop_ro("temp_bytes", [](PyProgram& self) { return self.program->temp_bytes; })
      .def_prop_ro("const_bytes", [](PyProgram& self) { return self.program->const_bytes; })
      .def_prop_ro(
          "barriers",
          [](PyProgram& self) {
            nb::dict out;
            out["recorded"] = self.program->barriers_recorded;
            out["minimal"] = self.program->barriers_min;
            out["named"] = self.program->barriers_named;
            out["whole_with_named"] = self.program->barriers_whole;
            uint32_t longest = 0;
            uint32_t in_runs = 0;
            for (size_t s = 0; s < self.program->steps.size();) {
              uint32_t run = self.program->steps[s].chain_run;
              if (run >= 2) {
                in_runs += run;
                longest = run > longest ? run : longest;
                s += run;
              } else {
                s += 1;
              }
            }
            out["launches_in_dependent_runs"] = in_runs;
            out["longest_dependent_run"] = longest;
            return out;
          })
      .def_prop_ro("n_inputs", [](PyProgram& self) { return self.program->inputs.size(); })
      .def_prop_ro("n_outputs", [](PyProgram& self) { return self.program->outputs.size(); })
      .def_prop_ro(
          "required",
          [](PyProgram& self) {
            // Per buffer: the bytes a run needs to exist in an input's buffer.
            nb::list out;
            for (uint64_t bytes : self.program->required) {
              out.append(bytes);
            }
            return out;
          });

  nb::class_<dense::Loop>(m, "DenseMTP")
      .def(nb::init<std::vector<int32_t>, int, std::vector<int32_t>, const std::vector<int32_t>&>())
      .def("prepare", &dense::Loop::prepare)
      .def("check", [](dense::Loop& loop, nb::list outputs, const std::vector<double>& draws, int depth) {
        if (draws.size() < 7) throw std::invalid_argument("dense uniform count");
        dense::Inputs arrays;
        for (auto item : outputs) arrays.push_back(as_array(item));
        dense::Decision r;
        auto why = loop.check(arrays, draws.data(), depth, r);
        return nb::make_tuple(why ? why : "", dense_record(r, depth));
      });

  nb::class_<PyEngine>(m, "Engine")
      .def(
          "__init__",
          [](PyEngine* self, const std::string& label, bool validate) {
            auto engine = std::make_unique<Engine>();
            std::string problem = engine->init();
            if (!problem.empty()) {
              throw std::runtime_error("mtplx engine: " + problem);
            }
            new (self) PyEngine();
            self->label = label;
            self->validate = validate;
            self->engine = std::move(engine);
          },
          "label"_a = "",
          "validate"_a = false)
      .def(
          "info",
          [](PyEngine& self) {
            nb::dict out;
            out["label"] = self.label;
            out["module_version"] = MTPLX_ENGINE_VERSION;
            out["native_api"] = kNativeApi;
            out["built_against_mlx"] = MTPLX_ENGINE_MLX_VERSION;
            out["built_against_nanobind"] = MTPLX_ENGINE_NANOBIND_VERSION;
            out["gpu_name"] = self.engine->gpu_name;
            out["gpu_arch"] = self.engine->gpu_arch;
            out["macos"] = os_version();
            out["encoder_class"] = encoder_class_name();
            out["device_class"] = device_class_name();
            out["direct_calls"] = original_encoder_imps().cls != Nil;
            return out;
          })
      .def(
          "describe",
          [](PyEngine&, nb::list arrays) {
            auto* held = new PyHeld();
            nb::object keeper = nb::cast(held, nb::rv_policy::take_ownership);
            nb::list out;
            for (nb::handle item : arrays) {
              out.append(describe_one(*as_array(item), held));
            }
            return nb::make_tuple(keeper, out);
          },
          "arrays"_a)
      .def(
          "record_begin",
          [](PyEngine&, const std::string& label) {
            // What MLX still has in flight must have run before the first
            // launch is recorded: a buffer's bytes are read at its first
            // bind, and work in flight could still be writing them.
            bool idle;
            {
              nb::gil_scoped_release release;
              idle = wait_for_mlx(2'000'000'000ull);
            }
            if (!idle) {
              throw std::runtime_error("record_begin: mlx_busy");
            }
            std::string problem = record_begin(label);
            if (!problem.empty()) {
              throw std::runtime_error("record_begin: " + problem);
            }
          },
          "label"_a = "")
      .def(
          "clone_layout",
          [](PyEngine& self, nb::handle array, uint64_t min_length, uint64_t pad) {
            return nb::cast(self.engine->clone_layout(*as_array(array), min_length, pad));
          },
          "array"_a,
          "min_length"_a = 0,
          "pad"_a = 0)
      .def(
          "mark_tail",
          [](PyEngine& self, nb::handle array, uint64_t seed) {
            const mx::array* a = as_array(array);
            nb::gil_scoped_release release;
            return self.engine->mark_tail(*a, seed);
          },
          "array"_a,
          "seed"_a)
      .def(
          "tail_intact",
          [](PyEngine& self, nb::handle array, uint64_t seed, uint64_t marked) {
            const mx::array* a = as_array(array);
            nb::gil_scoped_release release;
            return self.engine->tail_intact(*a, seed, marked);
          },
          "array"_a,
          "seed"_a,
          "marked"_a)
      .def(
          "relax_input",
          [](PyEngine& self, PyProgram& program, int index) {
            nb::gil_scoped_release release;
            return self.engine->relax_input(*program.program, index);
          },
          "program"_a,
          "index"_a)
      .def("last_short_detail", [](PyEngine& self) {
        nb::gil_scoped_release release;
        return self.engine->last_short_detail();
      })
      .def(
          "set_wait_floor_ms",
          [](PyEngine& self, uint64_t ms) { self.engine->set_wait_floor_ms(ms); },
          "ms"_a)
      .def("stuck", [](PyEngine& self) { return self.engine->stuck(); })
      .def(
          "wait_for_mlx",
          [](PyEngine&, uint64_t timeout_ms) {
            nb::gil_scoped_release release;
            return wait_for_mlx(timeout_ms * 1'000'000ull);
          },
          "timeout_ms"_a = 2000)
      .def(
          "record_mark",
          [](PyEngine&, const std::string& label) {
            std::string problem = record_mark(label);
            if (!problem.empty()) {
              throw std::runtime_error("record_mark: " + problem);
            }
          },
          "label"_a)
      .def(
          "record_end",
          [](PyEngine&) {
            auto* out = new PyTrace();
            std::string problem = record_end(&out->trace);
            if (!problem.empty()) {
              delete out;
              throw std::runtime_error("record_end: " + problem);
            }
            return nb::cast(out, nb::rv_policy::take_ownership);
          })
      .def("recording", [](PyEngine&) { return recording_on_this_thread(); })
      .def(
          "pin",
          [](PyEngine& self, nb::list arrays) {
            nb::list slots;
            for (nb::handle item : arrays) {
              const mx::array* array = as_array(item);
              if (array->status() == mx::array::Status::unscheduled) {
                slots.append(-2);  // not evaluated yet: skipped, the caller is told
                continue;
              }
              if (array->buffer().ptr() == nullptr) {
                slots.append(-1);  // empty
                continue;
              }
              slots.append(self.engine->pin(*array));
            }
            return slots;
          },
          "arrays"_a)
      .def(
          "pin_slot",
          [](PyEngine& self, uint64_t pointer) {
            return self.engine->pin_slot_for((const void*)(uintptr_t)pointer);
          },
          "pointer"_a)
      .def("pin_count", [](PyEngine& self) { return self.engine->pin_count(); })
      .def(
          "pin_for_model",
          [](PyEngine& self, const std::string& model_id, nb::list arrays) {
            nb::list slots;
            for (nb::handle item : arrays) {
              const mx::array* array = as_array(item);
              if (array->status() == mx::array::Status::unscheduled) {
                slots.append(-2);
                continue;
              }
              if (array->buffer().ptr() == nullptr) {
                slots.append(-1);
                continue;
              }
              slots.append(self.engine->pin_for_model(model_id, *array));
            }
            return slots;
          },
          "model_id"_a,
          "arrays"_a)
      .def(
          "retire_model_pins",
          [](PyEngine& self, const std::string& model_id) {
            nb::gil_scoped_release release;
            return self.engine->retire_model_pins(model_id);
          },
          "model_id"_a)
      .def("retire_all_pins", [](PyEngine& self) {
        nb::gil_scoped_release release;
        return self.engine->retire_all_pins();
      })
      .def(
          "seal",
          [](PyEngine& self, nb::tuple spec) {
            ProgramSpec parsed = parse_spec(spec);
            std::string error;
            auto* out = new PyProgram();
            out->program = self.engine->seal(std::move(parsed), &error);
            if (out->program == nullptr) {
              delete out;
              throw std::runtime_error("seal: " + error);
            }
            return nb::cast(out, nb::rv_policy::take_ownership);
          },
          "spec"_a)
      .def(
          "can_run",
          [](PyEngine& self, PyProgram& program, nb::list inputs, int extra_refs) {
            nb::tuple kept = nb::tuple(inputs);
            std::vector<const mx::array*> arrays;
            arrays.reserve(nb::len(kept));
            for (nb::handle item : kept) {
              arrays.push_back(as_array(item));
            }
            if (arrays.size() == program.program->inputs.size() &&
                python_holders_exceed(program, kept, 2 + extra_refs)) {
              return std::string("state_shared");
            }
            // As a run would answer: an input in a buffer shorter than the
            // recorded one is copied into a longer one by the run itself.
            std::vector<int> grow;
            nb::gil_scoped_release release;
            return self.engine->can_run(*program.program, arrays, true, true, true, &grow);
          },
          "program"_a,
          "inputs"_a,
          "extra_refs"_a = 1)
      .def(
          "run",
          [](PyEngine& self,
             PyProgram& program,
             nb::list inputs,
             bool serial,
             bool profile,
             bool skip_drain,
             int split,
             int extra_refs,
             int dispatch,
             int barriers,
             int min_run,
             bool copy_inline,
             bool null_encoder,
             int fill,
             nb::object after_step) {
            // A tuple of our own keeps every input object alive while the
            // interpreter lock is released, without adding a holder to the
            // arrays themselves.
            nb::tuple kept = nb::tuple(inputs);
            std::vector<const mx::array*> arrays;
            arrays.reserve(nb::len(kept));
            for (nb::handle item : kept) {
              arrays.push_back(as_array(item));
            }
            if (arrays.size() == program.program->inputs.size() &&
                python_holders_exceed(program, kept, 2 + extra_refs)) {
              {
                nb::gil_scoped_release release;
                self.engine->count_refusal("state_shared");
              }
              return nb::make_tuple("state_shared", nb::list());
            }
            RunOptions options;
            options.dispatch = serial ? (int)kSerial : dispatch;
            options.barriers = barriers;
            options.min_run = min_run;
            options.copy_inline = copy_inline;
            options.null_encoder = null_encoder;
            options.profile = profile;
            options.skip_drain = skip_drain;
            options.split = split;
            options.fill = fill;
            // A Python error inside the observer ends the observing, not the
            // run: the GPU work is already committed launch by launch.
            std::string observer_error;
            if (!after_step.is_none()) {
              options.after_step = [&after_step, &observer_error](size_t step) {
                if (!observer_error.empty()) {
                  return;
                }
                nb::gil_scoped_acquire lock;
                try {
                  after_step(step);
                } catch (nb::python_error& error) {
                  observer_error = error.what();
                }
              };
            }
            std::vector<mx::array> outputs;
            outputs.reserve(program.program->outputs.size());
            std::string reason;
            {
              nb::gil_scoped_release release;
              reason = self.engine->run(*program.program, arrays, &outputs, options);
            }
            if (!observer_error.empty()) {
              throw std::runtime_error("after_step: " + observer_error);
            }
            nb::list result;
            if (reason.empty()) {
              for (mx::array& out : outputs) {
                result.append(nb::cast(std::move(out)));
              }
            }
            return nb::make_tuple(reason, result);
          },
          "program"_a,
          "inputs"_a,
          "serial"_a = false,
          "profile"_a = false,
          "skip_drain"_a = false,
          "split"_a = 0,
          "extra_refs"_a = 1,
          "dispatch"_a = 0,
          "barriers"_a = 0,
          "min_run"_a = 4,
          "copy_inline"_a = false,
          "null_encoder"_a = false,
          "fill"_a = -1,
          "after_step"_a = nb::none())
      .def(
          "submit",
          [](PyEngine& self,
             PyProgram& program,
             nb::list inputs,
             int split,
             int extra_refs,
             int dispatch,
             int barriers,
             int min_run,
             bool encode_early) {
            // The first half of a run: returns once the launches are
            // committed.  "" means in flight; any other answer is a reason
            // exactly as `run` gives one.
            nb::tuple kept = nb::tuple(inputs);
            std::vector<const mx::array*> arrays;
            arrays.reserve(nb::len(kept));
            for (nb::handle item : kept) {
              arrays.push_back(as_array(item));
            }
            if (arrays.size() == program.program->inputs.size() &&
                python_holders_exceed(program, kept, 2 + extra_refs)) {
              {
                nb::gil_scoped_release release;
                self.engine->count_refusal("state_shared");
              }
              return std::string("state_shared");
            }
            RunOptions options;
            options.dispatch = dispatch;
            options.barriers = barriers;
            options.min_run = min_run;
            options.split = split;
            options.encode_early = encode_early;
            nb::gil_scoped_release release;
            return self.engine->submit(program.program, arrays, options);
          },
          "program"_a,
          "inputs"_a,
          "split"_a = 0,
          "extra_refs"_a = 1,
          "dispatch"_a = 0,
          "barriers"_a = 0,
          "min_run"_a = 4,
          "encode_early"_a = false)
      .def(
          "lead",
          [](PyEngine& self,
             PyProgram& program,
             nb::list inputs,
             int split,
             int extra_refs,
             int dispatch,
             int barriers,
             int min_run) {
            // (reason, outputs): committed, and the next run follows it.
            nb::tuple kept = nb::tuple(inputs);
            std::vector<const mx::array*> arrays;
            arrays.reserve(nb::len(kept));
            for (nb::handle item : kept) {
              arrays.push_back(as_array(item));
            }
            std::vector<mx::array> outputs;
            std::string reason;
            const bool shared = arrays.size() == program.program->inputs.size() &&
                python_holders_exceed(program, kept, 2 + extra_refs);
            RunOptions options;
            options.split = split;
            options.dispatch = dispatch;
            options.barriers = barriers;
            options.min_run = min_run;
            {
              nb::gil_scoped_release release;
              if (shared) {
                self.engine->count_refusal("state_shared");
                reason = "state_shared";
              } else {
                reason = self.engine->lead(program.program, arrays, &outputs, options);
              }
            }
            nb::list result;
            if (reason.empty()) {
              for (mx::array& out : outputs) {
                result.append(nb::cast(std::move(out)));
              }
            }
            return nb::make_tuple(reason, result);
          },
          "program"_a,
          "inputs"_a,
          "split"_a = 0,
          "extra_refs"_a = 1,
          "dispatch"_a = 0,
          "barriers"_a = 0,
          "min_run"_a = 4)
      .def("finish_leads", [](PyEngine& self, size_t keep) {
        nb::gil_scoped_release release;
        return self.engine->finish_leads(keep);
      }, "keep"_a = 0)
      .def("lead_runs", [](PyEngine& self) {
        nb::list runs;
        for (const RunStats& stats : self.engine->take_lead_stats()) {
          runs.append(stats_dict(stats, true));
        }
        return runs;
      })
      .def(
          "collect",
          [](PyEngine& self, uint64_t timeout_ms) {
            // The second half: (reason, outputs).  "pending" means the GPU
            // has not finished; nothing was touched and the call can be
            // made again.
            std::vector<mx::array> outputs;
            std::string reason;
            {
              nb::gil_scoped_release release;
              reason = self.engine->collect(&outputs, timeout_ms * 1'000'000ull);
            }
            nb::list result;
            if (reason.empty()) {
              for (mx::array& out : outputs) {
                result.append(nb::cast(std::move(out)));
              }
            }
            return nb::make_tuple(reason, result);
          },
          "timeout_ms"_a)
      .def("dense_replay", [](
          PyEngine& self, PyProgram& program, nb::list inputs, dense::Loop& loop,
          const std::vector<double>& draws, int depth, int first_leaf, bool rotary,
          int max_rows, int limit, const std::vector<int>& banks, bool streaming,
          int split, int extra_refs, int dispatch, int barriers, int min_run) {
        nb::tuple kept(inputs);
        dense::Inputs arrays;
        for (auto item : kept) arrays.push_back(as_array(item));
        dense::Burst result;
        if (arrays.size() == program.program->inputs.size() &&
            python_holders_exceed(program, kept, 2 + extra_refs)) {
          result.reason = "state_shared";
        } else {
          RunOptions options;
          options.split = split;
          options.dispatch = dispatch;
          options.barriers = barriers;
          options.min_run = min_run;
          nb::gil_scoped_release release;
          result = loop.replay(*self.engine, *program.program, arrays, options, draws,
                               depth, first_leaf, rotary, max_rows, limit, banks, streaming);
        }
        nb::list outputs, records;
        for (auto& out : result.outputs) outputs.append(nb::cast(std::move(out)));
        for (auto& r : result.records) records.append(dense_record(r, depth));
        return nb::make_tuple(result.reason, outputs, records, result.executed, stats_dict(result.stats));
      })
      .def("batch_mtp_step", &batch_mtp_step, "first"_a, "last"_a, "context"_a,
           "draft_cache"_a, "target_cache"_a, "table"_a, "ple_layer"_a, "mult"_a, "sizes"_a,
           "offsets"_a, "eos"_a, "proposals"_a, "publish"_a,
           "extra_inputs"_a = nb::tuple(), "active_mask"_a = uint64_t(0))
      .def("batch_mtp_copy_step", &batch_mtp_step, "first"_a, "last"_a, "context"_a,
           "draft_cache"_a, "target_cache"_a, "table"_a, "ple_layer"_a, "mult"_a, "sizes"_a,
           "offsets"_a, "eos"_a, "proposals"_a, "publish"_a,
           "extra_inputs"_a = nb::tuple(), "active_mask"_a = uint64_t(0))
      .def(
          "step_round",
          [](PyEngine& self,
             PyProgram& program,
             nb::list inputs,
             int packet_output,
             int rows,
             int commit_output,
             int split,
             int extra_refs,
             int dispatch,
             int barriers,
             int min_run,
             bool encode_early) {
            nb::tuple kept = nb::tuple(inputs);
            std::vector<const mx::array*> arrays;
            arrays.reserve(nb::len(kept));
            for (nb::handle item : kept) {
              arrays.push_back(as_array(item));
            }
            if (arrays.size() == program.program->inputs.size() &&
                python_holders_exceed(program, kept, 2 + extra_refs)) {
              {
                nb::gil_scoped_release release;
                self.engine->count_refusal("state_shared");
              }
              return nb::make_tuple(std::string("state_shared"), nb::list(), nb::none(), nb::none());
            }
            RunOptions options;
            options.dispatch = dispatch;
            options.barriers = barriers;
            options.min_run = min_run;
            options.split = split;
            options.encode_early = encode_early;
            RoundStepResult step;
            {
              nb::gil_scoped_release release;
              step = self.engine->step_round(
                  *program.program, arrays, options, packet_output, rows, commit_output);
            }
            nb::list result;
            nb::object pkt_obj = nb::none();
            nb::object com_obj = nb::none();
            if (step.reason.empty()) {
              for (mx::array& out : step.outputs) {
                result.append(nb::cast(std::move(out)));
              }
              if (step.has_packet) {
                nb::list toks;
                for (int32_t tok : step.tokens) {
                  toks.append(tok);
                }
                nb::list probs;
                for (float p : step.probs) {
                  probs.append((double)p);
                }
                pkt_obj = nb::make_tuple(step.accepted, step.status, toks, probs);
              }
              if (step.has_commit) {
                com_obj = nb::make_tuple(step.kept, step.emitted);
              }
            }
            return nb::make_tuple(step.reason, result, pkt_obj, com_obj);
          },
          "program"_a,
          "inputs"_a,
          "packet_output"_a = 0,
          "rows"_a = 1,
          "commit_output"_a = -1,
          "split"_a = 0,
          "extra_refs"_a = 1,
          "dispatch"_a = 0,
          "barriers"_a = 0,
          "min_run"_a = 4,
          "encode_early"_a = false)
      .def(
          "set_spin_lead_us",
          [](PyEngine& self, uint64_t us) { self.engine->set_spin_lead_us(us); },
          "us"_a)
      .def("spin_lead_us", [](PyEngine& self) { return self.engine->spin_lead_us(); })
      .def("give_up", [](PyEngine& self) {
        nb::gil_scoped_release release;
        self.engine->give_up();
      })
      .def("in_flight", [](PyEngine& self) { return self.engine->in_flight(); })
      .def(
          "peek",
          [](PyEngine& self, PyProgram& program, int buffer, int64_t offset, int64_t length) {
            // Only meaningful inside after_step: the bytes of one program
            // buffer as they are now.  The offset is in the recorded buffer;
            // an input's buffer is read where this call's array sits.
            Engine::Peek peek = self.engine->peek(*program.program, buffer);
            if (peek.bytes == nullptr) {
              throw std::runtime_error("peek: the buffer is not bound (call from after_step)");
            }
            int64_t start = offset + peek.shift;
            if (start < 0 || (size_t)start > peek.length) {
              throw std::runtime_error("peek: offset outside the buffer");
            }
            size_t count = peek.length - (size_t)start;
            if (length >= 0 && (size_t)length < count) {
              count = (size_t)length;
            }
            return nb::bytes((const char*)peek.bytes + start, count);
          },
          "program"_a,
          "buffer"_a,
          "offset"_a = 0,
          "length"_a = -1)
      .def(
          "peek_digest",
          [](PyEngine& self, PyProgram& program, int buffer, int64_t offset, int64_t length) {
            // The same region as peek, as (bytes read, 64-bit digest): for
            // buffers too large to copy at every launch.
            Engine::Peek peek = self.engine->peek(*program.program, buffer);
            if (peek.bytes == nullptr) {
              throw std::runtime_error("peek: the buffer is not bound (call from after_step)");
            }
            int64_t start = offset + peek.shift;
            if (start < 0 || (size_t)start > peek.length) {
              throw std::runtime_error("peek: offset outside the buffer");
            }
            size_t count = peek.length - (size_t)start;
            if (length >= 0 && (size_t)length < count) {
              count = (size_t)length;
            }
            const uint8_t* data = peek.bytes + start;
            uint64_t lanes[4] = {
                0x9E3779B97F4A7C15ull, 0xC2B2AE3D27D4EB4Full, 0x165667B19E3779F9ull,
                0x27D4EB2F165667C5ull};
            size_t i = 0;
            {
              nb::gil_scoped_release release;
              for (; i + 32 <= count; i += 32) {
                for (int lane = 0; lane < 4; ++lane) {
                  uint64_t word;
                  std::memcpy(&word, data + i + 8 * (size_t)lane, 8);
                  uint64_t v = (lanes[lane] ^ word) * 0x9E3779B97F4A7C15ull;
                  lanes[lane] = (v << 31) | (v >> 33);
                }
              }
            }
            uint64_t digest = lanes[0] ^ (lanes[1] * 3) ^ (lanes[2] * 5) ^ (lanes[3] * 7);
            for (; i < count; ++i) {
              digest = (digest ^ data[i]) * 0x100000001B3ull;
            }
            digest ^= (uint64_t)count * 0x9E3779B97F4A7C15ull;
            return nb::make_tuple((uint64_t)count, digest);
          },
          "program"_a,
          "buffer"_a,
          "offset"_a = 0,
          "length"_a = -1)
      .def(
          "settle",
          [](PyEngine&, nb::list arrays, uint64_t timeout_us) {
            nb::tuple kept = nb::tuple(arrays);
            std::vector<const mx::array*> pointers;
            for (nb::handle item : kept) {
              pointers.push_back(as_array(item));
            }
            nb::gil_scoped_release release;
            return Engine::settle(pointers, timeout_us);
          },
          "arrays"_a,
          "timeout_us"_a = 5000)
      .def(
          "layout_key",
          [](PyEngine&, nb::list arrays, const std::vector<size_t>& pages) {
            // One number for what a recording depends on in its inputs: each
            // one's type, shape and the strides that address elements.  FNV-1a.
            // The inputs in `pages` are banks reached by page number: how many
            // pages they hold is not part of it.
            uint64_t hash = 1469598103934665603ull;
            auto mix = [&hash](uint64_t value) {
              for (int k = 0; k < 8; ++k) {
                hash ^= (value >> (8 * k)) & 0xff;
                hash *= 1099511628211ull;
              }
            };
            size_t index = 0;
            for (nb::handle item : arrays) {
              const mx::array* array = as_array(item);
              mix((uint64_t)array->dtype().val());
              mx::Shape shape = array->shape();
              if (std::find(pages.begin(), pages.end(), index++) != pages.end() && !shape.empty()) {
                shape[0] = 0;
              }
              mix(shape.size());
              if (array->status() == mx::array::Status::unscheduled) {
                for (auto extent : shape) {
                  mix((uint64_t)extent);
                }
                mix(0x6c617a79ull);  // not evaluated: its strides are not known yet
                continue;
              }
              const auto& strides = array->strides();
              for (size_t d = 0; d < shape.size(); ++d) {
                mix((uint64_t)shape[d]);
                mix(shape[d] > 1 ? (uint64_t)strides[d] : 0);
              }
            }
            return hash;
          },
          "arrays"_a,
          "pages"_a = std::vector<size_t>{})
      .def("last_run", [](PyEngine& self) { return stats_dict(self.engine->last()); })
      .def(
          "last_profile",
          [](PyEngine& self) {
            nb::list out;
            for (const StepTime& time : self.engine->last_profile()) {
              KernelInfo* kernel = kernel_by_id(time.kernel);
              out.append(nb::make_tuple(
                  time.kernel, kernel ? kernel->name : std::string(), time.gpu_ns, time.wall_ns));
            }
            return out;
          })
      .def("release_idle_temporaries", [](PyEngine& self) { return self.engine->release_idle_temporaries(); })
      .def(
          "counters",
          [](PyEngine& self) {
            uint64_t settle_waits = 0;
            uint64_t settle_wait_ns = 0;
            std::unordered_map<std::string, uint64_t> refusals;
            {
              nb::gil_scoped_release release;
              settle_waits = self.engine->settle_waits();
              settle_wait_ns = self.engine->settle_wait_ns();
              refusals = self.engine->refusals();
            }
            nb::dict out = stats_dict(self.engine->total());
            out["runs"] = self.engine->runs();
            out["settle_waits"] = settle_waits;
            out["settle_wait_ns"] = settle_wait_ns;
            out["pool_bytes"] = self.engine->pool_bytes();
            out["pool_slots"] = self.engine->pool_slots();
            out["pins"] = self.engine->pin_count();
            out["kernels"] = kernel_count();
            out["pipelines_seen"] = pipelines_seen();
            nb::dict refused;
            for (const auto& [reason, count] : refusals) {
              refused[reason.c_str()] = count;
            }
            out["refused"] = refused;
            return out;
          })
      .def("synchronize", [](PyEngine& self) {
        nb::gil_scoped_release release;
        self.engine->synchronize();
      });

  // --------------------------------------------------- V3 Pure-Metal Registry
  nb::class_<PyV3Registry>(m, "V3MetalRegistry")
      .def(
          "__init__",
          [](PyV3Registry* self,
             const std::string& kernel_dir,
             size_t max_pipelines,
             size_t max_libraries,
             int force_chip_tier) {
            const auto tier = (force_chip_tier >= 0 && force_chip_tier <= 3)
                ? static_cast<mtplx::v3_abi::ChipTier>(force_chip_tier)
                : mtplx::v3_abi::ChipTier::kUnknown;
            auto reg = std::make_shared<V3MetalRegistry>(
                kernel_dir, max_pipelines, max_libraries, tier);
            std::string err = reg->init(nil);
            if (!err.empty()) {
              throw std::runtime_error("V3MetalRegistry: " + err);
            }
            new (self) PyV3Registry();
            self->registry = std::move(reg);
          },
          "kernel_dir"_a = "",
          "max_pipelines"_a = 512,
          "max_libraries"_a = 64,
          "force_chip_tier"_a = 0)
      .def("device_info", [](PyV3Registry& self) {
        return caps_dict(self.registry->capabilities());
      })
      .def(
          "set_kernel_dir",
          [](PyV3Registry& self, const std::string& dir) { self.registry->set_kernel_dir(dir); },
          "kernel_dir"_a)
      .def(
          "compile_file",
          [](PyV3Registry& self,
             const std::string& filename,
             const std::string& function_name,
             nb::list constants,
             const std::string& model_id,
             bool fast_math,
             nb::dict extra_defines,
             int chip_tier_override) {
            V3CompileSpec spec = parse_v3_compile_spec(
                function_name, constants, model_id, fast_math, extra_defines, chip_tier_override);
            V3PipelineHandle handle;
            std::string err;
            {
              nb::gil_scoped_release release;
              err = self.registry->compile_file(filename, spec, &handle);
            }
            if (!err.empty()) {
              throw std::runtime_error("V3MetalRegistry.compile_file: " + err);
            }
            return pipeline_handle_dict(handle);
          },
          "filename"_a,
          "function_name"_a,
          "constants"_a = nb::list(),
          "model_id"_a = "",
          "fast_math"_a = false,
          "extra_defines"_a = nb::dict(),
          "chip_tier_override"_a = 0)
      .def(
          "compile_source",
          [](PyV3Registry& self,
             const std::string& source_name,
             const std::string& source,
             const std::string& function_name,
             nb::list constants,
             const std::string& model_id,
             bool fast_math,
             nb::dict extra_defines,
             const std::string& include_dir,
             int chip_tier_override) {
            V3CompileSpec spec = parse_v3_compile_spec(
                function_name, constants, model_id, fast_math, extra_defines, chip_tier_override);
            V3PipelineHandle handle;
            std::string err;
            {
              nb::gil_scoped_release release;
              err = self.registry->compile_source(source_name, source, spec, &handle, include_dir);
            }
            if (!err.empty()) {
              throw std::runtime_error("V3MetalRegistry.compile_source: " + err);
            }
            return pipeline_handle_dict(handle);
          },
          "source_name"_a,
          "source"_a,
          "function_name"_a,
          "constants"_a = nb::list(),
          "model_id"_a = "",
          "fast_math"_a = false,
          "extra_defines"_a = nb::dict(),
          "include_dir"_a = "",
          "chip_tier_override"_a = 0)
      .def(
          "has_pipeline",
          [](PyV3Registry& self, const std::string& cache_key) {
            return self.registry->has_pipeline(cache_key);
          },
          "cache_key"_a)
      .def(
          "set_serving_mode",
          [](PyV3Registry& self, bool serving) { self.registry->set_serving_mode(serving); },
          "serving"_a)
      .def("serving_mode", [](PyV3Registry& self) { return self.registry->serving_mode(); })
      .def("pipelines_created_while_serving", [](PyV3Registry& self) {
        return self.registry->pipelines_created_while_serving();
      })
      .def("reset_serving_counters", [](PyV3Registry& self) {
        self.registry->reset_serving_counters();
      })
      .def(
          "pin_buffer_for_model",
          [](PyV3Registry& self, const std::string& model_id, nb::handle array_h) {
            const mx::array* arr = as_array(array_h);
            return self.registry->pin_buffer_for_model(model_id, *arr);
          },
          "model_id"_a,
          "array"_a)
      .def(
          "retire_model_pins",
          [](PyV3Registry& self, const std::string& model_id) {
            V3RetireResult r;
            {
              nb::gil_scoped_release release;
              r = self.registry->retire_model_pins(model_id);
            }
            nb::dict out;
            out["evicted_pipelines"] = r.evicted_pipelines;
            out["evicted_libraries"] = r.evicted_libraries;
            out["retired_buffer_pins"] = r.retired_buffer_pins;
            return out;
          },
          "model_id"_a)
      .def("clear_all", [](PyV3Registry& self) {
        V3RetireResult r;
        {
          nb::gil_scoped_release release;
          r = self.registry->clear_all();
        }
        nb::dict out;
        out["evicted_pipelines"] = r.evicted_pipelines;
        out["evicted_libraries"] = r.evicted_libraries;
        out["retired_buffer_pins"] = r.retired_buffer_pins;
        return out;
      })
      .def("stats", [](PyV3Registry& self) {
        V3RegistryStats s = self.registry->stats();
        nb::dict out;
        out["cached_pipelines"] = s.cached_pipelines;
        out["cached_libraries"] = s.cached_libraries;
        out["pinned_buffers"] = s.pinned_buffers;
        out["max_pipelines"] = s.max_pipelines;
        out["max_libraries"] = s.max_libraries;
        out["compile_count"] = s.compile_count;
        out["library_compile_count"] = s.library_compile_count;
        out["cache_hits"] = s.cache_hits;
        out["evictions"] = s.evictions;
        out["pipelines_created_while_serving"] = s.pipelines_created_while_serving;
        out["serving_mode"] = s.serving_mode;
        out["device_name"] = s.caps.device_name;
        out["gpu_arch"] = s.caps.gpu_arch;
        out["os_build"] = s.caps.os_build;
        out["chip_tier"] = static_cast<uint32_t>(s.caps.chip_tier);
        out["supports_metal4"] = s.caps.supports_metal4;
        out["gpu_cores"] = s.caps.gpu_cores;
        out["recommended_min_tgs"] = s.caps.recommended_min_tgs;
        return out;
      });

  // --------------------------------------------------- V3 Direct Round Builder
  nb::class_<PyV3RoundBuilder>(m, "V3RoundBuilder")
      .def(
          "__init__",
          [](PyV3RoundBuilder* self, PyV3Registry& registry, nb::bytes profile_bytes) {
            mtplx::v3_abi::ExecutionProfileABI prof{};
            prof.abi_version = mtplx::v3_abi::kAbiVersion;
            if (profile_bytes.size() > 0) {
              if (profile_bytes.size() != sizeof(prof)) {
                throw nb::value_error("profile_bytes size mismatch for ExecutionProfileABI (176 B)");
              }
              std::memcpy(&prof, profile_bytes.c_str(), sizeof(prof));
            }
            auto builder = std::make_unique<V3RoundBuilder>(registry.registry, prof);
            std::string err = builder->init();
            if (!err.empty()) {
              throw std::runtime_error("V3RoundBuilder: " + err);
            }
            new (self) PyV3RoundBuilder();
            self->builder = std::move(builder);
          },
          "registry"_a,
          "profile_bytes"_a = nb::bytes("", 0))
      .def("close", [](PyV3RoundBuilder& self) {
        nb::gil_scoped_release release;
        self.builder->close();
      })
      .def("is_open", [](PyV3RoundBuilder& self) { return self.builder->is_open(); })
      .def(
          "set_profile",
          [](PyV3RoundBuilder& self, nb::bytes profile_bytes) {
            mtplx::v3_abi::ExecutionProfileABI prof{};
            if (profile_bytes.size() != sizeof(prof)) {
              throw nb::value_error("profile_bytes size mismatch for ExecutionProfileABI (176 B)");
            }
            std::memcpy(&prof, profile_bytes.c_str(), sizeof(prof));
            self.builder->set_profile(prof);
          },
          "profile_bytes"_a)
      .def("get_profile", [](PyV3RoundBuilder& self) {
        const auto& prof = self.builder->profile();
        return nb::bytes(reinterpret_cast<const char*>(&prof), sizeof(prof));
      })
      .def(
          "warm_builtin_kernels",
          [](PyV3RoundBuilder& self, const std::string& model_id) {
            std::string err;
            {
              nb::gil_scoped_release release;
              err = self.builder->warm_builtin_kernels(model_id);
            }
            if (!err.empty()) {
              throw std::runtime_error("warm_builtin_kernels: " + err);
            }
          },
          "model_id"_a = "")
      .def(
          "set_grammar_row_masks",
          [](PyV3RoundBuilder& self, nb::list row_masks) {
            std::vector<std::vector<uint32_t>> masks;
            masks.reserve(nb::len(row_masks));
            for (nb::handle row : row_masks) {
              std::vector<uint32_t> words;
              for (nb::handle w : nb::cast<nb::sequence>(row)) {
                words.push_back(nb::cast<uint32_t>(w));
              }
              masks.push_back(std::move(words));
            }
            self.builder->set_grammar_row_masks(std::move(masks));
          },
          "row_masks"_a)
      .def(
          "set_grammar_callback_ptr",
          [](PyV3RoundBuilder& self, uint64_t fn_ptr, uint64_t user_ctx) {
            auto fn = reinterpret_cast<V3GrammarMaskCallback>((uintptr_t)fn_ptr);
            self.builder->set_grammar_callback(fn, reinterpret_cast<void*>((uintptr_t)user_ctx));
          },
          "fn_ptr"_a,
          "user_ctx"_a = 0)
      .def("clear_grammar_callback", [](PyV3RoundBuilder& self) {
        self.builder->clear_grammar_callback();
      })
      .def(
          "dispatch_kernel",
          [](PyV3RoundBuilder& self,
             const std::string& pso_key,
             nb::list buffers,
             nb::list inlines,
             nb::tuple grid,
             nb::tuple group,
             bool dispatch_threads,
             nb::list tg_memory,
             uint64_t timeout_ms) {
            nb::dict d;
            d["pso_key"] = pso_key;
            d["buffers"] = buffers;
            d["inlines"] = inlines;
            d["grid"] = grid;
            d["group"] = group;
            d["dispatch_threads"] = dispatch_threads;
            d["tg_memory"] = tg_memory;
            V3DispatchStep step = parse_v3_dispatch_step(d);
            V3RoundTiming timing;
            std::string err;
            {
              nb::gil_scoped_release release;
              err = self.builder->dispatch_single(step, timeout_ms * 1'000'000ull, &timing);
            }
            if (!err.empty()) {
              throw std::runtime_error("dispatch_kernel: " + err);
            }
            return timing_dict(timing);
          },
          "pso_key"_a,
          "buffers"_a,
          "inlines"_a = nb::list(),
          "grid"_a = nb::make_tuple(1, 1, 1),
          "group"_a = nb::make_tuple(1, 1, 1),
          "dispatch_threads"_a = false,
          "tg_memory"_a = nb::list(),
          "timeout_ms"_a = 2000)
      .def(
          "execute_two_cb_round",
          [](PyV3RoundBuilder& self,
             nb::bytes slot_bytes,
             nb::bytes commit_bytes,
             nb::list cb0_steps_py,
             nb::list cb1_steps_py,
             nb::object grammar_py,
             nb::object kv_commit_py,
             nb::object gdn_commit_py,
             bool cancel_after_cb0,
             uint64_t timeout_ms) {
            mtplx::v3_abi::RoundSlotInputABI slot{};
            if (slot_bytes.size() != sizeof(slot)) {
              throw nb::value_error("slot_bytes size mismatch for RoundSlotInputABI (168 B)");
            }
            std::memcpy(&slot, slot_bytes.c_str(), sizeof(slot));

            mtplx::v3_abi::DecisionCommitABI commit{};
            if (commit_bytes.size() != sizeof(commit)) {
              throw nb::value_error("commit_bytes size mismatch for DecisionCommitABI (192 B)");
            }
            std::memcpy(&commit, commit_bytes.c_str(), sizeof(commit));

            std::vector<V3DispatchStep> cb0_steps;
            cb0_steps.reserve(nb::len(cb0_steps_py));
            for (nb::handle item : cb0_steps_py) {
              cb0_steps.push_back(parse_v3_dispatch_step(nb::cast<nb::dict>(item)));
            }
            std::vector<V3DispatchStep> cb1_steps;
            cb1_steps.reserve(nb::len(cb1_steps_py));
            for (nb::handle item : cb1_steps_py) {
              cb1_steps.push_back(parse_v3_dispatch_step(nb::cast<nb::dict>(item)));
            }

            V3GrammarMaskSpec gspec;
            if (!grammar_py.is_none()) {
              nb::dict gd = nb::cast<nb::dict>(grammar_py);
              gspec.enabled = true;
              gspec.logits = *as_array(gd["logits"]);
              gspec.vocab_size = nb::cast<uint32_t>(gd["vocab_size"]);
              gspec.dtype_code =
                  gd.contains("dtype_code") ? nb::cast<uint32_t>(gd["dtype_code"]) : 2u;
            }

            V3KvTreeCommitSpec kvspec;
            if (!kv_commit_py.is_none()) {
              nb::dict kd = nb::cast<nb::dict>(kv_commit_py);
              kvspec.enabled = true;
              kvspec.keys = *as_array(kd["keys"]);
              kvspec.values = *as_array(kd["values"]);
              kvspec.new_k = *as_array(kd["new_k"]);
              kvspec.new_v = *as_array(kd["new_v"]);
              if (kd.contains("page_map") && !kd["page_map"].is_none()) {
                kvspec.has_page_map = true;
                kvspec.page_map = *as_array(kd["page_map"]);
              }
              kvspec.is_ring = kd.contains("is_ring") ? nb::cast<bool>(kd["is_ring"]) : false;
              kvspec.page_size_tokens = kd.contains("page_size_tokens")
                  ? nb::cast<uint32_t>(kd["page_size_tokens"])
                  : 0u;
              kvspec.elem_bytes =
                  kd.contains("elem_bytes") ? nb::cast<uint32_t>(kd["elem_bytes"]) : 2u;
            }

            V3GdnTreeCommitSpec gdnspec;
            if (!gdn_commit_py.is_none()) {
              nb::dict dd = nb::cast<nb::dict>(gdn_commit_py);
              gdnspec.enabled = true;
              gdnspec.commit_pso_key = nb::cast<std::string>(dd["commit_pso_key"]);
              gdnspec.s_state = *as_array(dd["s_state"]);
              gdnspec.k_buf = *as_array(dd["k_buf"]);
              gdnspec.v_buf = *as_array(dd["v_buf"]);
              gdnspec.decay_buf = *as_array(dd["decay_buf"]);
              gdnspec.beta_buf = *as_array(dd["beta_buf"]);
              nb::bytes desc_raw = nb::cast<nb::bytes>(dd["desc_bytes"]);
              if (desc_raw.size() != sizeof(MtplxGdnTreeDescHost)) {
                throw nb::value_error("gdn_commit desc_bytes size mismatch (48 B)");
              }
              std::memcpy(&gdnspec.desc, desc_raw.c_str(), sizeof(gdnspec.desc));
            }

            V3RoundExecutionResult res;
            {
              nb::gil_scoped_release release;
              res = self.builder->execute_two_cb_round(
                  slot,
                  commit,
                  cb0_steps,
                  cb1_steps,
                  gspec,
                  kvspec,
                  gdnspec,
                  cancel_after_cb0,
                  timeout_ms * 1'000'000ull);
            }

            nb::dict out;
            out["error"] = res.error;
            out["status"] = static_cast<uint32_t>(res.status);
            out["flight_abi"] = nb::bytes(
                reinterpret_cast<const char*>(&res.flight_abi), sizeof(res.flight_abi));
            out["commit_abi"] = nb::bytes(
                reinterpret_cast<const char*>(&res.commit_abi), sizeof(res.commit_abi));
            out["receipt_abi"] = nb::bytes(
                reinterpret_cast<const char*>(&res.receipt_abi), sizeof(res.receipt_abi));
            out["timing"] = timing_dict(res.timing);
            out["receipt"] = receipt_to_dict(res.receipt_abi);
            return out;
          },
          "slot_bytes"_a,
          "commit_bytes"_a,
          "cb0_steps"_a = nb::list(),
          "cb1_steps"_a = nb::list(),
          "grammar"_a = nb::none(),
          "kv_commit"_a = nb::none(),
          "gdn_commit"_a = nb::none(),
          "cancel_after_cb0"_a = false,
          "timeout_ms"_a = 2000)
      .def(
          "plan_grid",
          [](PyV3RoundBuilder& self,
             const std::string& kernel_kind,
             nb::dict params,
             uint32_t override_cores) {
            auto get_u32 = [&](const char* key, uint32_t def) -> uint32_t {
              return params.contains(key) ? nb::cast<uint32_t>(params[key]) : def;
            };
            if (kernel_kind == "moe_affine_panel" || kernel_kind == "moe_affine_decode_gemv") {
              MtplxMoeAffineDescHost desc;
              desc.num_rows = get_u32("num_rows", 1);
              desc.num_experts = get_u32("num_experts", 256);
              desc.top_k = get_u32("top_k", 8);
              desc.hidden_dim = get_u32("hidden_dim", 2048);
              desc.intermediate_dim = get_u32("intermediate_dim", 512);
              desc.bits = get_u32("bits", 4);
              desc.group_size = get_u32("group_size", 64);
              desc.split_k = get_u32("split_k", 0);
              const bool is_gemv = (kernel_kind == "moe_affine_decode_gemv");
              const uint32_t max_m_tiles = get_u32("max_m_tiles", 1);
              return grid_plan_dict(
                  self.builder->plan_moe_affine_grid(desc, is_gemv, max_m_tiles, override_cores));
            }
            if (kernel_kind == "gdn_tree_step") {
              MtplxGdnTreeDescHost desc;
              desc.batch_size = get_u32("batch_size", 1);
              desc.num_heads = get_u32("num_heads", 32);
              desc.num_k_heads = get_u32("num_k_heads", 16);
              desc.dv = get_u32("dv", 128);
              desc.dk = get_u32("dk", 128);
              desc.num_nodes = get_u32("num_nodes", 4);
              desc.split_k = get_u32("split_k", 0);
              return grid_plan_dict(self.builder->plan_gdn_tree_grid(desc, override_cores));
            }
            if (kernel_kind == "hc_pre_mix") {
              MtplxHcDecodeDescHost desc;
              desc.num_rows = get_u32("num_rows", 1);
              desc.hc_count = get_u32("hc_count", 4);
              desc.hidden_dim = get_u32("hidden_dim", 5120);
              desc.split_h = get_u32("split_h", 0);
              return grid_plan_dict(self.builder->plan_hc_pre_mix_grid(desc, override_cores));
            }
            if (kernel_kind == "smode_kv_rot") {
              MtplxSmodeKvRotDescHost desc;
              desc.num_q_heads = get_u32("num_q_heads", 32);
              desc.num_kv_heads = get_u32("num_kv_heads", 4);
              desc.head_dim = get_u32("head_dim", 128);
              desc.quant_len = get_u32("quant_len", 4096);
              desc.q_len = get_u32("q_len", 1);
              desc.num_splits = get_u32("num_splits", 0);
              return grid_plan_dict(self.builder->plan_smode_kv_rot_grid(desc, override_cores));
            }
            throw nb::value_error(("unknown kernel_kind for plan_grid: " + kernel_kind).c_str());
          },
          "kernel_kind"_a,
          "params"_a,
          "override_cores"_a = 0)
      .def(
          "run_cross_queue_order_probe",
          [](PyV3RoundBuilder& self, uint64_t wait_timeout_ms) {
            V3CrossQueueProbeResult r;
            {
              nb::gil_scoped_release release;
              r = self.builder->run_cross_queue_order_probe(wait_timeout_ms);
            }
            nb::dict out;
            out["passed"] = r.passed;
            out["detail"] = r.detail;
            out["fast_q2_completed_first"] = r.fast_q2_completed_first;
            out["wait_timed_out_while_q1_in_flight"] = r.wait_timed_out_while_q1_in_flight;
            out["q1_still_zero_at_timeout"] = r.q1_still_zero_at_timeout;
            out["wait_succeeded_after_q1_released"] = r.wait_succeeded_after_q1_released;
            out["q1_written_value"] = r.q1_written_value;
            out["q2_written_value"] = r.q2_written_value;
            out["own_queue_copied_value"] = r.own_queue_copied_value;
            out["own_queues_during"] = r.own_queues_during;
            out["external_in_flight_at_timeout"] = r.external_in_flight_at_timeout;
            return out;
          },
          "wait_timeout_ms"_a = 10)
      .def("receipt_bytes", [](PyV3RoundBuilder& self) {
        auto r = self.builder->receipt();
        return nb::bytes(reinterpret_cast<const char*>(&r), sizeof(r));
      })
      .def("receipt_dict", [](PyV3RoundBuilder& self) {
        return receipt_to_dict(self.builder->receipt());
      })
      .def(
          "record_decline",
          [](PyV3RoundBuilder& self, uint32_t reason_code, const std::string& reason_label) {
            self.builder->record_decline(reason_code, reason_label);
          },
          "reason_code"_a,
          "reason_label"_a);

  nb::class_<PyPleAsyncHandle>(m, "PleAsyncHandle")
      .def("done", [](const PyPleAsyncHandle& h) {
        return !h.task || h.task->finished.load(std::memory_order_acquire);
      })
      .def_ro("joined", &PyPleAsyncHandle::joined);

  nb::class_<PyPleSsdTable>(m, "PleSsdTable")
      .def(
          "__init__",
          [](PyPleSsdTable* self,
             const std::string& path,
             int64_t weights_offset,
             int64_t weights_nbytes,
             int64_t row_stride_bytes,
             int64_t num_rows,
             int64_t dim,
             int64_t bits,
             int64_t group_size,
             int64_t scales_offset,
             int64_t scales_nbytes,
             int64_t biases_offset,
             int64_t biases_nbytes,
             const std::string& scales_dtype,
             bool pin_metadata,
             const std::string& scales_path,
             const std::string& biases_path,
             int64_t scales_stride_bytes,
             int64_t biases_stride_bytes,
             int madvise_mode,
             int64_t coalesce_gap_bytes,
             int64_t max_coalesce_span_bytes,
             bool disable_readahead,
             bool nocache,
             int64_t small_mincore_limit,
             int64_t hot_cache_mb) {
            if (weights_offset < 0 || weights_nbytes < 0 || row_stride_bytes < 0 ||
                num_rows < 0 || dim < 0 || bits < 0 || group_size < 0 ||
                scales_offset < 0 || scales_nbytes < 0 || biases_offset < 0 ||
                biases_nbytes < 0 || scales_stride_bytes < 0 || biases_stride_bytes < 0 ||
                coalesce_gap_bytes < 0 || max_coalesce_span_bytes < 0 ||
                small_mincore_limit < 0 || hot_cache_mb < 0) {
              throw nb::value_error("PleSsdTable: offsets, sizes, and counts must be non-negative");
            }
            if (dim > std::numeric_limits<uint32_t>::max() ||
                bits > std::numeric_limits<uint32_t>::max() ||
                group_size > std::numeric_limits<uint32_t>::max() ||
                small_mincore_limit > std::numeric_limits<uint32_t>::max() ||
                hot_cache_mb > std::numeric_limits<uint32_t>::max()) {
              throw nb::value_error(
                  "PleSsdTable: dim, bits, group_size, small_mincore_limit, and hot_cache_mb must fit in uint32");
            }
            PleSsdConfig cfg;
            cfg.path = path;
            cfg.scales_path = scales_path;
            cfg.biases_path = biases_path;
            cfg.weights_offset = static_cast<uint64_t>(weights_offset);
            cfg.weights_nbytes = static_cast<uint64_t>(weights_nbytes);
            cfg.row_stride_bytes = static_cast<uint64_t>(row_stride_bytes);
            cfg.num_rows = static_cast<uint64_t>(num_rows);
            cfg.dim = static_cast<uint32_t>(dim);
            cfg.bits = static_cast<uint32_t>(bits);
            cfg.group_size = static_cast<uint32_t>(group_size);
            cfg.scales_offset = static_cast<uint64_t>(scales_offset);
            cfg.scales_nbytes = static_cast<uint64_t>(scales_nbytes);
            cfg.scales_stride_bytes = static_cast<uint64_t>(scales_stride_bytes);
            cfg.biases_offset = static_cast<uint64_t>(biases_offset);
            cfg.biases_nbytes = static_cast<uint64_t>(biases_nbytes);
            cfg.biases_stride_bytes = static_cast<uint64_t>(biases_stride_bytes);
            cfg.scales_dtype = parse_ple_dtype_arg(scales_dtype, "scales_dtype");
            cfg.pin_metadata = pin_metadata;
            cfg.madvise_mode = madvise_mode;
            cfg.disable_readahead = disable_readahead;
            cfg.nocache = nocache;
            cfg.small_mincore_limit = static_cast<uint32_t>(small_mincore_limit);
            cfg.hot_cache_mb = static_cast<uint32_t>(hot_cache_mb);
            cfg.coalesce_gap_bytes = static_cast<uint64_t>(coalesce_gap_bytes);
            cfg.max_coalesce_span_bytes = static_cast<uint64_t>(max_coalesce_span_bytes);

            std::shared_ptr<PleSsdTable> tbl;
            {
              nb::gil_scoped_release release;
              tbl = PleSsdTable::open(cfg);
            }
            new (self) PyPleSsdTable{std::move(tbl)};
          },
          "path"_a,
          "weights_offset"_a,
          "weights_nbytes"_a,
          "row_stride_bytes"_a,
          "num_rows"_a,
          "dim"_a,
          "bits"_a,
          "group_size"_a = 32,
          "scales_offset"_a = 0,
          "scales_nbytes"_a = 0,
          "biases_offset"_a = 0,
          "biases_nbytes"_a = 0,
          "scales_dtype"_a = std::string("bf16"),
          "pin_metadata"_a = true,
          nb::kw_only(),
          "scales_path"_a = std::string(),
          "biases_path"_a = std::string(),
          "scales_stride_bytes"_a = 0,
          "biases_stride_bytes"_a = 0,
          "madvise_mode"_a = 1,
          "coalesce_gap_bytes"_a = 4096,
          "max_coalesce_span_bytes"_a = 262144,
          "disable_readahead"_a = true,
          "nocache"_a = false,
          "small_mincore_limit"_a = 512,
          "hot_cache_mb"_a = 64)
      .def("close", [](PyPleSsdTable& self) {
        if (self.table) {
          nb::gil_scoped_release release;
          self.table->close();
        }
      })
      .def("__enter__", [](nb::handle self) { return nb::borrow(self); })
      .def(
          "__exit__",
          [](PyPleSsdTable& self, nb::object, nb::object, nb::object) {
            if (self.table) {
              nb::gil_scoped_release release;
              self.table->close();
            }
          },
          "exc_type"_a = nb::none(),
          "exc_val"_a = nb::none(),
          "exc_tb"_a = nb::none())
      .def_prop_ro("closed", [](const PyPleSsdTable& self) {
        return !self.table || self.table->is_closed();
      })
      .def_prop_ro("num_rows", [](const PyPleSsdTable& self) { return self.table->num_rows(); })
      .def_prop_ro("dim", [](const PyPleSsdTable& self) { return self.table->dim(); })
      .def_prop_ro("bits", [](const PyPleSsdTable& self) { return self.table->bits(); })
      .def_prop_ro("group_size", [](const PyPleSsdTable& self) { return self.table->group_size(); })
      .def_prop_ro("weight_cols", [](const PyPleSsdTable& self) { return self.table->weight_cols(); })
      .def_prop_ro("meta_cols", [](const PyPleSsdTable& self) { return self.table->meta_cols(); })
      .def_prop_ro("scales_dtype", [](const PyPleSsdTable& self) {
        return std::string(ple_dtype_name(self.table->scales_dtype()));
      })
      .def_prop_ro("pin_metadata", [](const PyPleSsdTable& self) {
        return self.table->metadata_pinned();
      })
      .def_prop_ro("pinned_meta_bytes", [](const PyPleSsdTable& self) {
        return self.table->pinned_meta_bytes();
      })
      .def_prop_ro("disable_readahead", [](const PyPleSsdTable& self) {
        return self.table->disable_readahead();
      })
      .def_prop_ro("nocache", [](const PyPleSsdTable& self) {
        return self.table->nocache();
      })
      .def_prop_ro("small_mincore_limit", [](const PyPleSsdTable& self) {
        return self.table->small_mincore_limit();
      })
      .def_prop_ro("hot_cache_mb", [](const PyPleSsdTable& self) {
        return self.table->hot_cache_mb();
      })
      .def_prop_ro("hot_cache_slots", [](const PyPleSsdTable& self) {
        return self.table->hot_cache_slots();
      })
      .def_prop_ro("hot_cache_bytes", [](const PyPleSsdTable& self) {
        return self.table->hot_cache_bytes();
      })
      .def(
          "gather_u4_sync",
          [](PyPleSsdTable& self, nb::handle row_ids_obj) {
            PleRowIdsView ids;
            ids.bind(row_ids_obj);
            PleSsdTable& tbl = *self.table;
            const size_t n = ids.count;
            const bool has_meta = tbl.has_metadata();
            PleAlignedBuffer w_buf;
            PleAlignedBuffer s_buf;
            PleAlignedBuffer b_buf;
            {
              nb::gil_scoped_release release;
              w_buf = PleAlignedBuffer(n * tbl.weight_row_bytes());
              if (has_meta) {
                s_buf = PleAlignedBuffer(n * tbl.meta_row_bytes());
                b_buf = PleAlignedBuffer(n * tbl.meta_row_bytes());
              }
              tbl.gather_raw_into(
                  ids.ptr,
                  n,
                  w_buf.ptr,
                  has_meta ? s_buf.ptr : nullptr,
                  has_meta ? b_buf.ptr : nullptr);
            }
            nb::object py_w = wrap_ple_2d(
                std::move(w_buf), n, tbl.weight_cols(), ple_raw_dlpack_dtype(tbl.weight_dtype()));
            if (!has_meta) {
              return nb::make_tuple(std::move(py_w), nb::none(), nb::none());
            }
            const nb::dlpack::dtype mdt = ple_raw_dlpack_dtype(tbl.scales_dtype());
            nb::object py_s = wrap_ple_2d(std::move(s_buf), n, tbl.meta_cols(), mdt);
            nb::object py_b = wrap_ple_2d(std::move(b_buf), n, tbl.meta_cols(), mdt);
            return nb::make_tuple(std::move(py_w), std::move(py_s), std::move(py_b));
          },
          "row_ids"_a)
      .def(
          "gather_batch",
          [](PyPleSsdTable& self,
             nb::handle row_ids_obj,
             nb::object out_weight,
             nb::object out_scales,
             nb::object out_biases) {
            PleRowIdsView ids;
            ids.bind(row_ids_obj);
            PleSsdTable& tbl = *self.table;
            const size_t n = ids.count;
            const bool has_meta = tbl.has_metadata();
            const size_t w_bytes = n * tbl.weight_row_bytes();
            const size_t m_bytes = has_meta ? (n * tbl.meta_row_bytes()) : 0;

            PleWritableBuf ext_w, ext_s, ext_b;
            ext_w.bind(out_weight, w_bytes, "out_weight");
            if (has_meta) {
              ext_s.bind(out_scales, m_bytes, "out_scales");
              ext_b.bind(out_biases, m_bytes, "out_biases");
            } else if (!out_scales.is_none() || !out_biases.is_none()) {
              throw nb::value_error("PleSsdTable: unquantized table has no scales/biases");
            }

            PleAlignedBuffer own_w, own_s, own_b;
            {
              nb::gil_scoped_release release;
              if (!ext_w.provided) own_w = PleAlignedBuffer(w_bytes);
              if (has_meta && !ext_s.provided) own_s = PleAlignedBuffer(m_bytes);
              if (has_meta && !ext_b.provided) own_b = PleAlignedBuffer(m_bytes);
              tbl.gather_raw_into(
                  ids.ptr,
                  n,
                  ext_w.provided ? ext_w.ptr : own_w.ptr,
                  has_meta ? (ext_s.provided ? ext_s.ptr : own_s.ptr) : nullptr,
                  has_meta ? (ext_b.provided ? ext_b.ptr : own_b.ptr) : nullptr);
            }

            nb::object py_w = ext_w.provided
                ? out_weight
                : wrap_ple_2d(
                      std::move(own_w),
                      n,
                      tbl.weight_cols(),
                      ple_raw_dlpack_dtype(tbl.weight_dtype()));
            if (!has_meta) {
              return nb::make_tuple(std::move(py_w), nb::none(), nb::none());
            }
            const nb::dlpack::dtype mdt = ple_raw_dlpack_dtype(tbl.scales_dtype());
            nb::object py_s = ext_s.provided
                ? out_scales
                : wrap_ple_2d(std::move(own_s), n, tbl.meta_cols(), mdt);
            nb::object py_b = ext_b.provided
                ? out_biases
                : wrap_ple_2d(std::move(own_b), n, tbl.meta_cols(), mdt);
            return nb::make_tuple(std::move(py_w), std::move(py_s), std::move(py_b));
          },
          "row_ids"_a,
          "out_weight"_a = nb::none(),
          "out_scales"_a = nb::none(),
          "out_biases"_a = nb::none())
      .def(
          "gather_indexed_sync",
          [](PyPleSsdTable& self,
             nb::handle unique_ids_obj,
             nb::handle inverse_obj,
             bool include_weight,
             bool include_scales,
             bool include_biases) {
            PleRowIdsView uniq;
            uniq.bind(unique_ids_obj);
            PleU32IndicesView inv;
            inv.bind(inverse_obj);
            PleSsdTable& tbl = *self.table;
            const size_t n_out = inv.count;
            const bool want_w = include_weight;
            const bool want_s = include_scales && tbl.has_metadata();
            const bool want_b = include_biases && tbl.has_metadata();
            PleAlignedBuffer w_buf, s_buf, b_buf;
            {
              nb::gil_scoped_release release;
              if (want_w) w_buf = PleAlignedBuffer(n_out * tbl.weight_row_bytes());
              if (want_s) s_buf = PleAlignedBuffer(n_out * tbl.meta_row_bytes());
              if (want_b) b_buf = PleAlignedBuffer(n_out * tbl.meta_row_bytes());
              tbl.gather_indexed_into(
                  uniq.ptr,
                  uniq.count,
                  inv.ptr,
                  n_out,
                  want_w ? w_buf.ptr : nullptr,
                  want_s ? s_buf.ptr : nullptr,
                  want_b ? b_buf.ptr : nullptr);
            }
            const nb::dlpack::dtype mdt = ple_raw_dlpack_dtype(tbl.scales_dtype());
            nb::object py_w = want_w
                ? wrap_ple_2d(
                      std::move(w_buf),
                      n_out,
                      tbl.weight_cols(),
                      ple_raw_dlpack_dtype(tbl.weight_dtype()))
                : nb::none();
            nb::object py_s = want_s
                ? wrap_ple_2d(std::move(s_buf), n_out, tbl.meta_cols(), mdt)
                : nb::none();
            nb::object py_b = want_b
                ? wrap_ple_2d(std::move(b_buf), n_out, tbl.meta_cols(), mdt)
                : nb::none();
            return nb::make_tuple(std::move(py_w), std::move(py_s), std::move(py_b));
          },
          "unique_ids"_a,
          "inverse"_a,
          "include_weight"_a = true,
          "include_scales"_a = true,
          "include_biases"_a = true)
      .def(
          "gather_dequant_f16_sync",
          [](PyPleSsdTable& self, nb::handle row_ids_obj, nb::object out_dtype_obj) {
            PleRowIdsView ids;
            ids.bind(row_ids_obj);
            PleSsdTable& tbl = *self.table;
            const PleDtype out_dt = out_dtype_obj.is_none()
                ? PleDtype::kF16
                : resolve_dequant_out_dtype(tbl, out_dtype_obj);
            const size_t n = ids.count;
            PleAlignedBuffer out_buf;
            {
              nb::gil_scoped_release release;
              out_buf = PleAlignedBuffer(n * static_cast<size_t>(tbl.dim()) * ple_dtype_itemsize(out_dt));
              tbl.gather_dequant_into(ids.ptr, n, out_dt, out_buf.ptr);
            }
            return wrap_ple_2d(std::move(out_buf), n, tbl.dim(), ple_dequant_dlpack_dtype(out_dt));
          },
          "row_ids"_a,
          "out_dtype"_a = nb::none())
      .def(
          "gather_dequant_bf16_sync",
          [](PyPleSsdTable& self, nb::handle row_ids_obj) {
            PleRowIdsView ids;
            ids.bind(row_ids_obj);
            PleSsdTable& tbl = *self.table;
            const size_t n = ids.count;
            PleAlignedBuffer out_buf;
            {
              nb::gil_scoped_release release;
              out_buf = PleAlignedBuffer(n * static_cast<size_t>(tbl.dim()) * sizeof(uint16_t));
              tbl.gather_dequant_into(ids.ptr, n, PleDtype::kBF16, out_buf.ptr);
            }
            return wrap_ple_2d(
                std::move(out_buf), n, tbl.dim(), ple_dequant_dlpack_dtype(PleDtype::kBF16));
          },
          "row_ids"_a)
      .def(
          "gather_dequant_sync",
          [](PyPleSsdTable& self, nb::handle row_ids_obj, nb::object out_dtype_obj, nb::object out_obj) {
            PleRowIdsView ids;
            ids.bind(row_ids_obj);
            PleSsdTable& tbl = *self.table;
            const PleDtype out_dt = resolve_dequant_out_dtype(tbl, out_dtype_obj);
            const size_t n = ids.count;
            const size_t nbytes = n * static_cast<size_t>(tbl.dim()) * ple_dtype_itemsize(out_dt);
            PleWritableBuf ext;
            ext.bind(out_obj, nbytes, "out");
            PleAlignedBuffer own;
            {
              nb::gil_scoped_release release;
              if (!ext.provided) own = PleAlignedBuffer(nbytes);
              tbl.gather_dequant_into(ids.ptr, n, out_dt, ext.provided ? ext.ptr : own.ptr);
            }
            if (ext.provided) {
              return out_obj;
            }
            return wrap_ple_2d(std::move(own), n, tbl.dim(), ple_dequant_dlpack_dtype(out_dt));
          },
          "row_ids"_a,
          "out_dtype"_a = nb::none(),
          "out"_a = nb::none())
      .def(
          "gather_dequant_mlx_sync",
          [](PyPleSsdTable& self, nb::handle row_ids_obj, nb::object out_dtype_obj) {
            PleRowIdsView ids;
            ids.bind(row_ids_obj);
            PleSsdTable& tbl = *self.table;
            const PleDtype out_dt = resolve_dequant_out_dtype(tbl, out_dtype_obj);
            const mx::Dtype mx_dt = ple_mlx_float_dtype(out_dt);
            const size_t n = ids.count;
            if (n > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
              throw nb::value_error("PleSsdTable: row count exceeds MLX int32 shape limit");
            }
            if (n == 0) {
              tbl.gather_dequant_into(nullptr, 0, out_dt, nullptr);
              return mx::zeros({0, static_cast<int32_t>(tbl.dim())}, mx_dt);
            }
            const size_t nbytes = n * static_cast<size_t>(tbl.dim()) * ple_dtype_itemsize(out_dt);
            mx::array out({static_cast<int32_t>(n), static_cast<int32_t>(tbl.dim())}, mx_dt, nullptr, {});
            out.set_data(mx::allocator::malloc(nbytes));
            auto* dst = static_cast<uint8_t*>(
                mx::allocator::Buffer(const_cast<void*>(out.buffer().ptr())).raw_ptr());
            {
              nb::gil_scoped_release release;
              tbl.gather_dequant_into(ids.ptr, n, out_dt, dst);
            }
            out.set_status(mx::array::Status::available);
            return out;
          },
          "row_ids"_a,
          "out_dtype"_a = nb::none())
      .def(
          "stage_async",
          [](PyPleSsdTable& self,
             nb::handle row_ids_obj,
             bool dequant,
             nb::object out_dtype_obj,
             nb::object out_obj) {
            PleRowIdsView ids;
            ids.bind(row_ids_obj);
            PleSsdTable& tbl = *self.table;
            const bool has_out = !out_obj.is_none();
            if (has_out && !dequant) {
              throw nb::value_error("PleSsdTable: stage_async 'out' requires dequant=True");
            }
            const PleDtype out_dt = dequant ? resolve_dequant_out_dtype(tbl, out_dtype_obj)
                                            : tbl.scales_dtype();
            const size_t n = ids.count;
            std::unique_ptr<PleWritableBuf> ext;
            uint8_t* ext_ptr = nullptr;
            if (has_out) {
              const size_t nbytes =
                  n * static_cast<size_t>(tbl.dim()) * ple_dtype_itemsize(out_dt);
              ext = std::make_unique<PleWritableBuf>();
              ext->bind(out_obj, nbytes, "out");
              ext_ptr = ext->ptr;
            }
            std::vector<uint64_t> owned = ids.copy_to_vec();
            ids.release();
            std::shared_ptr<PleAsyncTask> task;
            {
              nb::gil_scoped_release release;
              if (has_out) {
                task = tbl.stage_async_into(std::move(owned), out_dt, ext_ptr);
              } else {
                task = tbl.stage_async(std::move(owned), dequant, out_dt);
              }
            }
            return PyPleAsyncHandle{
                std::move(task),
                false,
                has_out ? std::move(out_obj) : nb::none(),
                std::move(ext),
                has_out};
          },
          "row_ids"_a,
          "dequant"_a = false,
          "out_dtype"_a = nb::none(),
          "out"_a = nb::none())
      .def(
          "join",
          [](PyPleSsdTable& self, PyPleAsyncHandle& handle) -> nb::object {
            if (handle.joined || !handle.task) {
              throw nb::value_error("PleSsdTable: async handle already joined");
            }
            if (handle.task->table.get() != self.table.get()) {
              throw nb::value_error("PleSsdTable: async handle belongs to a different table");
            }
            handle.joined = true;
            const bool has_ext = handle.has_external_out;
            handle.has_external_out = false;
            std::shared_ptr<PleAsyncTask> task = std::move(handle.task);
            std::unique_ptr<PleWritableBuf> ext = std::move(handle.ext_buf);
            nb::object ext_obj = std::move(handle.out_obj);
            PleAsyncResult res;
            {
              nb::gil_scoped_release release;
              res = PleSsdTable::join_async(task);
            }
            ext.reset();
            if (has_ext) {
              return ext_obj;
            }
            const PleSsdTable& tbl = *self.table;
            if (res.dequant) {
              return wrap_ple_2d(
                  std::move(res.dequant_out),
                  res.num_rows,
                  tbl.dim(),
                  ple_dequant_dlpack_dtype(res.out_dtype));
            }
            nb::object py_w = wrap_ple_2d(
                std::move(res.weights),
                res.num_rows,
                tbl.weight_cols(),
                ple_raw_dlpack_dtype(tbl.weight_dtype()));
            if (!tbl.has_metadata()) {
              return nb::make_tuple(std::move(py_w), nb::none(), nb::none());
            }
            const nb::dlpack::dtype mdt = ple_raw_dlpack_dtype(tbl.scales_dtype());
            nb::object py_s = wrap_ple_2d(std::move(res.scales), res.num_rows, tbl.meta_cols(), mdt);
            nb::object py_b = wrap_ple_2d(std::move(res.biases), res.num_rows, tbl.meta_cols(), mdt);
            return nb::make_tuple(std::move(py_w), std::move(py_s), std::move(py_b));
          },
          "handle"_a)
      .def("stats", [](const PyPleSsdTable& self) { return ple_stats_dict(self.table->stats()); })
      .def("reset_stats", [](PyPleSsdTable& self) { self.table->reset_stats(); });
}
