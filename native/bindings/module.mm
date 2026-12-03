// The Python module mtplx._engine.
//
// Thin by design: Python owns the policy (what to record, how a trace becomes
// a program, when to fall back) and this file moves data across.  The module
// shares MLX's array type with mlx.core, so it has to be built with the same
// nanobind MLX was built with and in MLX's type domain.

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#import "../engine/executor.h"
#include "../engine/history_rows.h"
#import "../engine/v3_metal_registry.h"
#import "../engine/v3_round_builder.h"

#include <mach-o/dyld.h>
#include <cstdlib>
#include <cstring>
#include <new>
#include <stdexcept>

#include "mlx/memory.h"
#include "mlx/ops.h"
#include "mlx/transforms.h"

namespace nb = nanobind;
using namespace nb::literals;
using namespace mtplx_engine;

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

nb::dict stats_dict(const RunStats& stats) {
  nb::dict out;
  out["launches"] = stats.launches;
  out["command_buffers"] = stats.command_buffers;
  out["encode_ns"] = stats.encode_ns;
  out["gpu_ns"] = stats.gpu_ns;
  out["wall_ns"] = stats.wall_ns;
  out["cpu_ns"] = stats.cpu_ns;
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
  out["grown"] = stats.grown;
  out["grown_bytes"] = stats.grown_bytes;
  out["mallocs_encode"] = stats.mallocs_encode;
  out["mallocs_total"] = stats.mallocs_total;
  return out;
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
  // Fails with a TypeError when this module and mlx.core do not share types.
  m.def("abi_probe", [](const mx::array& a) { return (int64_t)a.size(); }, "a"_a);
  m.def("write_history_rows", &write_history_rows, "history"_a, "rows"_a, "offset"_a);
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
          [](PyEngine&, nb::list arrays) {
            // One number for what a recording depends on in its inputs: each
            // one's type, shape and the strides that address elements.  FNV-1a.
            uint64_t hash = 1469598103934665603ull;
            auto mix = [&hash](uint64_t value) {
              for (int k = 0; k < 8; ++k) {
                hash ^= (value >> (8 * k)) & 0xff;
                hash *= 1099511628211ull;
              }
            };
            for (nb::handle item : arrays) {
              const mx::array* array = as_array(item);
              mix((uint64_t)array->dtype().val());
              const auto& shape = array->shape();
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
          "arrays"_a)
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
}
