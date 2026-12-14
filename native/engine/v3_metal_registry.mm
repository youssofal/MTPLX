// MTPLX v3 Direct Pure-Metal Kernel Registry implementation.

#import "v3_metal_registry.h"

#import <CommonCrypto/CommonDigest.h>
#import <CoreFoundation/CoreFoundation.h>
#import <IOKit/IOKitLib.h>
#import <sys/sysctl.h>

#include <algorithm>
#include <cstring>
#include <fstream>
#include <sstream>

#include "mlx/allocator.h"

namespace mtplx_engine {

namespace {

std::string read_sysctl_string(const char* name) {
  size_t len = 0;
  if (sysctlbyname(name, nullptr, &len, nullptr, 0) != 0 || len == 0) {
    return "";
  }
  std::string out(len, '\0');
  if (sysctlbyname(name, out.data(), &len, nullptr, 0) != 0) {
    return "";
  }
  while (!out.empty() && out.back() == '\0') {
    out.pop_back();
  }
  return out;
}

uint32_t query_gpu_core_count_iokit() {
  uint32_t cores = 0;
  CFMutableDictionaryRef matching = IOServiceMatching("IOAccelerator");
  if (matching == nullptr) {
    return 0;
  }
  io_iterator_t iterator = IO_OBJECT_NULL;
  if (IOServiceGetMatchingServices(kIOMainPortDefault, matching, &iterator) != KERN_SUCCESS) {
    return 0;
  }
  io_registry_entry_t service = IO_OBJECT_NULL;
  while ((service = IOIteratorNext(iterator)) != IO_OBJECT_NULL) {
    CFTypeRef prop = IORegistryEntryCreateCFProperty(
        service, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0);
    if (prop != nullptr) {
      if (CFGetTypeID(prop) == CFNumberGetTypeID()) {
        int32_t val = 0;
        if (CFNumberGetValue((CFNumberRef)prop, kCFNumberSInt32Type, &val) && val > 0) {
          cores = static_cast<uint32_t>(val);
        }
      }
      CFRelease(prop);
    }
    IOObjectRelease(service);
    if (cores > 0) {
      break;
    }
  }
  IOObjectRelease(iterator);
  return cores;
}

uint32_t fallback_gpu_cores(const std::string& device_name) {
  if (device_name.find("Ultra") != std::string::npos) {
    if (device_name.find("M1 Ultra") != std::string::npos) {
      return 64u;
    }
    if (device_name.find("M2 Ultra") != std::string::npos) {
      return 76u;
    }
    return 80u;
  }
  if (device_name.find("Max") != std::string::npos) {
    return 40u;
  }
  if (device_name.find("Pro") != std::string::npos) {
    return 20u;
  }
  return 10u;
}

uint32_t recommended_tgs_for_cores(uint32_t cores, const std::string& device_name) {
  if (cores >= 64u || device_name.find("Ultra") != std::string::npos) {
    return 160u;  // Dual-die Ultra saturation target (>= 80-160 TGs)
  }
  if (cores >= 32u || device_name.find("Max") != std::string::npos) {
    return 80u;
  }
  if (cores >= 16u || device_name.find("Pro") != std::string::npos) {
    return 40u;
  }
  return 16u;
}

mtplx::v3_abi::ChipTier classify_chip_tier(
    const std::string& gpu_arch,
    const std::string& device_name,
    bool has_apple10_or_newer,
    bool has_apple9) {
  // NEVER gate kM5Nax on MTLGPUFamilyMetal4 (5002): macOS 26/27 exposes
  // Metal 4 across M1-M6, including non-BF16 M1/M2 and non-NAX M3/M4 GPUs.
  if (has_apple10_or_newer ||
      gpu_arch.find("g17") != std::string::npos ||
      gpu_arch.find("g18") != std::string::npos ||
      device_name.find("M5") != std::string::npos ||
      device_name.find("M6") != std::string::npos) {
    return mtplx::v3_abi::ChipTier::kM5Nax;
  }
  if (has_apple9 ||
      gpu_arch.find("g15") != std::string::npos ||
      gpu_arch.find("g16") != std::string::npos ||
      device_name.find("M3") != std::string::npos ||
      device_name.find("M4") != std::string::npos) {
    return mtplx::v3_abi::ChipTier::kM3M4;
  }
  if (gpu_arch.find("g13") != std::string::npos ||
      gpu_arch.find("g14") != std::string::npos ||
      device_name.find("M1") != std::string::npos ||
      device_name.find("M2") != std::string::npos) {
    return mtplx::v3_abi::ChipTier::kM1M2;
  }
  return mtplx::v3_abi::ChipTier::kM1M2;
}

std::string read_file_text(const std::string& path, std::string* error) {
  std::ifstream ifs(path, std::ios::in | std::ios::binary);
  if (!ifs.is_open()) {
    if (error != nullptr) {
      *error = "cannot_open_file: " + path;
    }
    return "";
  }
  std::ostringstream oss;
  oss << ifs.rdbuf();
  return oss.str();
}

std::string dirname_of(const std::string& path) {
  const size_t slash = path.find_last_of('/');
  if (slash == std::string::npos) {
    return ".";
  }
  return slash == 0 ? "/" : path.substr(0, slash);
}

std::string join_path(const std::string& base, const std::string& rel) {
  if (rel.empty()) {
    return base;
  }
  if (rel[0] == '/') {
    return rel;
  }
  if (base.empty() || base == ".") {
    return rel;
  }
  if (base.back() == '/') {
    return base + rel;
  }
  return base + "/" + rel;
}

std::string resolve_includes_recursive(
    const std::string& text,
    const std::string& include_dir,
    std::unordered_set<std::string>& stack,
    std::string* error) {
  std::istringstream iss(text);
  std::ostringstream out;
  std::string line;
  while (std::getline(iss, line)) {
    std::string trimmed = line;
    const size_t first = trimmed.find_first_not_of(" \t");
    if (first != std::string::npos) {
      trimmed = trimmed.substr(first);
    } else {
      trimmed.clear();
    }
    if (trimmed.rfind("#include", 0) == 0) {
      const size_t q1 = trimmed.find('"');
      const size_t q2 = (q1 != std::string::npos) ? trimmed.find('"', q1 + 1) : std::string::npos;
      if (q1 != std::string::npos && q2 != std::string::npos && q2 > q1 + 1) {
        const std::string rel = trimmed.substr(q1 + 1, q2 - q1 - 1);
        const std::string full_path = join_path(include_dir, rel);
        if (stack.count(full_path) != 0) {
          if (error != nullptr) {
            *error = "include_cycle: " + full_path;
          }
          return "";
        }
        std::string read_err;
        std::string inc_text = read_file_text(full_path, &read_err);
        if (!read_err.empty()) {
          if (error != nullptr) {
            *error = read_err;
          }
          return "";
        }
        stack.insert(full_path);
        std::string resolved =
            resolve_includes_recursive(inc_text, dirname_of(full_path), stack, error);
        stack.erase(full_path);
        if (error != nullptr && !error->empty()) {
          return "";
        }
        out << "// BEGIN_INCLUDE " << rel << "\n";
        out << resolved << "\n";
        out << "// END_INCLUDE " << rel << "\n";
        continue;
      }
    }
    out << line << "\n";
  }
  return out.str();
}

}  // namespace

V3MetalRegistry::V3MetalRegistry(
    std::string kernel_dir,
    size_t max_pipelines,
    size_t max_libraries,
    mtplx::v3_abi::ChipTier force_chip_tier)
    : kernel_dir_(std::move(kernel_dir)),
      max_pipelines_(std::max<size_t>(1, max_pipelines)),
      max_libraries_(std::max<size_t>(1, max_libraries)),
      force_chip_tier_(force_chip_tier) {}

V3MetalRegistry::~V3MetalRegistry() {
  clear_all();
  @autoreleasepool {
    device_ = nil;
  }
}

void V3MetalRegistry::set_kernel_dir(const std::string& dir) {
  std::lock_guard lock(mutex_);
  kernel_dir_ = dir;
}

std::string V3MetalRegistry::sha256_hex(const std::string& data) {
  unsigned char digest[CC_SHA256_DIGEST_LENGTH];
  CC_SHA256(data.data(), (CC_LONG)data.size(), digest);
  static constexpr char kHex[] = "0123456789abcdef";
  std::string hex;
  hex.resize(CC_SHA256_DIGEST_LENGTH * 2);
  for (size_t i = 0; i < CC_SHA256_DIGEST_LENGTH; ++i) {
    hex[2 * i] = kHex[(digest[i] >> 4) & 0xFu];
    hex[2 * i + 1] = kHex[digest[i] & 0xFu];
  }
  return hex;
}

std::string V3MetalRegistry::canonical_spec_key(const V3CompileSpec& spec) {
  std::ostringstream oss;
  oss << "fn=" << spec.function_name << "|fm=" << (spec.fast_math ? "1" : "0");
  if (!spec.constants.empty()) {
    std::vector<V3FunctionConstant> sorted = spec.constants;
    std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) {
      return a.index < b.index;
    });
    oss << "|fc=";
    for (size_t i = 0; i < sorted.size(); ++i) {
      if (i > 0) {
        oss << ",";
      }
      oss << sorted[i].index << ":" << (uint32_t)sorted[i].type << ":" << sorted[i].raw_bits;
    }
  }
  if (!spec.extra_defines.empty()) {
    std::vector<std::pair<std::string, std::string>> defs(
        spec.extra_defines.begin(), spec.extra_defines.end());
    std::sort(defs.begin(), defs.end());
    oss << "|def=";
    for (size_t i = 0; i < defs.size(); ++i) {
      if (i > 0) {
        oss << ",";
      }
      oss << defs[i].first << "=" << defs[i].second;
    }
  }
  return oss.str();
}

std::string V3MetalRegistry::resolve_local_includes(
    const std::string& source_text,
    const std::string& include_dir,
    std::string* error) {
  std::unordered_set<std::string> stack;
  return resolve_includes_recursive(source_text, include_dir, stack, error);
}

std::string V3MetalRegistry::init(id<MTLDevice> device) {
  std::lock_guard lock(mutex_);
  if (device_ != nil) {
    return "";
  }
  @autoreleasepool {
    if (device != nil) {
      device_ = device;
    } else {
      try {
        mx::allocator::Buffer probe = mx::allocator::malloc(64);
        if (probe.ptr() == nullptr) {
          return "no_metal_buffer";
        }
        id<MTLBuffer> buf = (__bridge id<MTLBuffer>)const_cast<void*>(probe.ptr());
        device_ = buf.device;
        mx::allocator::free(probe);
      } catch (const std::exception& err) {
        return std::string("mlx_allocator_failed: ") + err.what();
      }
    }
    if (device_ == nil) {
      device_ = MTLCreateSystemDefaultDevice();
    }
    if (device_ == nil) {
      return "no_metal_device";
    }
    detect_capabilities();
  }
  return "";
}

void V3MetalRegistry::detect_capabilities() {
  caps_ = V3DeviceCapabilities();
  caps_.device_name = device_.name.UTF8String ?: "";
  if (@available(macOS 14.0, *)) {
    caps_.gpu_arch = device_.architecture.name.UTF8String ?: "";
  }
  caps_.os_build = read_sysctl_string("kern.osversion");
  caps_.max_buffer_length = (uint64_t)device_.maxBufferLength;
  caps_.max_threadgroup_memory_length = (uint32_t)device_.maxThreadgroupMemoryLength;

  bool has_m4 = false;
  if (@available(macOS 26.0, *)) {
    // MTLGPUFamilyMetal4 == 5002 on macOS 26/27 SDK.
    // Exposed on M1-M6, so use ONLY for languageVersion selection on kM5Nax,
    // NEVER to infer BF16 or NAX support.
    has_m4 = [device_ supportsFamily:(MTLGPUFamily)5002];
  }
  if (!has_m4 && (caps_.gpu_arch.find("g17") != std::string::npos ||
                  caps_.gpu_arch.find("g18") != std::string::npos)) {
    if (@available(macOS 26.0, *)) {
      has_m4 = true;
    }
  }
  const bool has_apple9 = [device_ supportsFamily:MTLGPUFamilyApple9];
  // MTLGPUFamilyApple10 == 1010 (M5), MTLGPUFamilyApple11 == 1011 (M6).
  // Raw casts keep builds portable across macOS 14-27 SDKs.
  const bool has_apple10 = [device_ supportsFamily:(MTLGPUFamily)1010];
  const bool has_apple11 = [device_ supportsFamily:(MTLGPUFamily)1011];
  const bool has_apple10_or_newer = has_apple10 || has_apple11;

  caps_.supports_metal4 = has_m4;
  // Native BF16 is strictly gated on MTLGPUFamilyApple9 (M3+).
  caps_.supports_bfloat = has_apple9;

  uint32_t cores = query_gpu_core_count_iokit();
  if (cores == 0) {
    cores = fallback_gpu_cores(caps_.device_name);
  }
  caps_.gpu_cores = cores;
  caps_.recommended_min_tgs = recommended_tgs_for_cores(cores, caps_.device_name);

  if (force_chip_tier_ != mtplx::v3_abi::ChipTier::kUnknown) {
    caps_.chip_tier = force_chip_tier_;
    if (force_chip_tier_ == mtplx::v3_abi::ChipTier::kM1M2) {
      caps_.supports_bfloat = false;
    }
  } else {
    caps_.chip_tier = classify_chip_tier(
        caps_.gpu_arch, caps_.device_name, has_apple10_or_newer, has_apple9);
  }
}

bool V3MetalRegistry::library_in_use_locked(const std::string& lib_key) const {
  for (const auto& [pkey, pentry] : pipelines_) {
    (void)pkey;
    if (pentry.library_key == lib_key) {
      return true;
    }
  }
  return false;
}

void V3MetalRegistry::evict_pipelines_if_needed_locked() {
  while (pipelines_.size() > max_pipelines_ && !pso_lru_.empty()) {
    // Prefer evicting unscoped/unowned pipelines from the tail of the LRU first.
    auto victim_it = pso_lru_.end();
    for (auto it = std::prev(pso_lru_.end());; --it) {
      auto map_it = pipelines_.find(*it);
      if (map_it != pipelines_.end() && map_it->second.owner_models.empty()) {
        victim_it = it;
        break;
      }
      if (it == pso_lru_.begin()) {
        break;
      }
    }
    if (victim_it == pso_lru_.end()) {
      victim_it = std::prev(pso_lru_.end());
    }
    std::string victim_key = *victim_it;
    pso_lru_.erase(victim_it);
    pipelines_.erase(victim_key);
    ++evictions_;
  }
}

void V3MetalRegistry::evict_libraries_if_needed_locked() {
  while (libraries_.size() > max_libraries_ && !lib_lru_.empty()) {
    auto victim_it = lib_lru_.end();
    for (auto it = std::prev(lib_lru_.end());; --it) {
      if (!library_in_use_locked(*it)) {
        victim_it = it;
        break;
      }
      if (it == lib_lru_.begin()) {
        break;
      }
    }
    if (victim_it == lib_lru_.end()) {
      victim_it = std::prev(lib_lru_.end());
    }
    std::string victim_key = *victim_it;
    lib_lru_.erase(victim_it);
    libraries_.erase(victim_key);
    ++evictions_;
  }
}

std::string V3MetalRegistry::compile_file(
    const std::string& filename,
    const V3CompileSpec& spec,
    V3PipelineHandle* out) {
  std::string path;
  std::string inc_dir;
  {
    std::lock_guard lock(mutex_);
    path = (!filename.empty() && filename[0] == '/') ? filename : join_path(kernel_dir_, filename);
    inc_dir = dirname_of(path);
  }
  std::string read_err;
  std::string text = read_file_text(path, &read_err);
  if (!read_err.empty()) {
    return read_err;
  }
  return compile_source(filename, text, spec, out, inc_dir);
}

std::string V3MetalRegistry::compile_source(
    const std::string& source_name,
    const std::string& source_text,
    const V3CompileSpec& spec,
    V3PipelineHandle* out,
    const std::string& include_dir) {
  if (device_ == nil) {
    std::string init_err = init(nil);
    if (!init_err.empty()) {
      return init_err;
    }
  }
  if (spec.function_name.empty()) {
    return "empty_function_name";
  }

  std::string effective_inc = include_dir;
  if (effective_inc.empty()) {
    std::lock_guard lock(mutex_);
    effective_inc = kernel_dir_;
  }

  std::string include_err;
  std::string expanded = resolve_local_includes(source_text, effective_inc, &include_err);
  if (!include_err.empty()) {
    return include_err;
  }

  const mtplx::v3_abi::ChipTier tier =
      spec.chip_tier_override != mtplx::v3_abi::ChipTier::kUnknown
          ? spec.chip_tier_override
          : caps_.chip_tier;

  // Hash expanded source + sorted defines so header or define changes invalidate cache cleanly.
  std::ostringstream hash_input;
  hash_input << expanded << "\n---DEFINES---\n";
  if (!spec.extra_defines.empty()) {
    std::vector<std::pair<std::string, std::string>> defs(
        spec.extra_defines.begin(), spec.extra_defines.end());
    std::sort(defs.begin(), defs.end());
    for (const auto& [k, v] : defs) {
      hash_input << k << "=" << v << "\n";
    }
  }
  const std::string source_hash = sha256_hex(hash_input.str());
  const std::string spec_key = canonical_spec_key(spec);

  // Full cache keys keyed by (device_name, os_build, source_hash, chip_tier, spec_key).
  const std::string lib_key = caps_.device_name + "|" + caps_.os_build + "|" + source_hash + "|" +
      std::to_string((uint32_t)tier) + "|fm=" + (spec.fast_math ? "1" : "0");
  const std::string pso_key = caps_.device_name + "|" + caps_.os_build + "|" + source_hash + "|" +
      std::to_string((uint32_t)tier) + "|" + spec_key;

  // Fast path: check PSO cache hit under lock.
  {
    std::lock_guard lock(mutex_);
    auto found = pipelines_.find(pso_key);
    if (found != pipelines_.end()) {
      PipelineEntry& entry = found->second;
      if (!spec.model_id.empty()) {
        entry.owner_models.insert(spec.model_id);
        auto lit = libraries_.find(entry.library_key);
        if (lit != libraries_.end()) {
          lit->second.owner_models.insert(spec.model_id);
        }
      } else {
        entry.unscoped = true;
      }
      pso_lru_.splice(pso_lru_.begin(), pso_lru_, entry.lru_it);
      ++cache_hits_;
      if (out != nullptr) {
        out->cache_key = entry.key;
        out->library_key = entry.library_key;
        out->source_hash = entry.source_hash;
        out->spec_key = entry.spec_key;
        out->function_name = entry.function_name;
        out->chip_tier = entry.chip_tier;
        out->pso = entry.pso;
        out->max_total_threads_per_threadgroup = entry.max_total_threads_per_threadgroup;
        out->thread_execution_width = entry.thread_execution_width;
        out->static_threadgroup_memory_length = entry.static_threadgroup_memory_length;
        out->cache_hit = true;
      }
      return "";
    }
  }

  // Slow path: compile library (if missed) and specialize PSO outside the lock.
  @autoreleasepool {
    id<MTLLibrary> library = nil;
    bool compiled_new_lib = false;
    {
      std::lock_guard lock(mutex_);
      auto lit = libraries_.find(lib_key);
      if (lit != libraries_.end()) {
        library = lit->second.library;
        lib_lru_.splice(lib_lru_.begin(), lib_lru_, lit->second.lru_it);
      }
    }

    if (library == nil) {
      MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
      // Select language version cleanly by chip tier and runtime OS capability.
      if (tier == mtplx::v3_abi::ChipTier::kM5Nax && caps_.supports_metal4) {
        if (@available(macOS 26.0, *)) {
          opts.languageVersion = (MTLLanguageVersion)0x40000;  // Metal 4.0
        } else {
          opts.languageVersion = MTLLanguageVersion3_1;
        }
      } else if (tier == mtplx::v3_abi::ChipTier::kM1M2) {
        opts.languageVersion = MTLLanguageVersion2_4;
      } else {
        opts.languageVersion = MTLLanguageVersion3_1;
      }

      if (@available(macOS 15.0, *)) {
        opts.mathMode = spec.fast_math ? MTLMathModeFast : MTLMathModeSafe;
      } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        opts.fastMathEnabled = spec.fast_math ? YES : NO;
#pragma clang diagnostic pop
      }

      if (!spec.extra_defines.empty()) {
        NSMutableDictionary<NSString*, NSObject*>* macros =
            [NSMutableDictionary dictionaryWithCapacity:spec.extra_defines.size()];
        for (const auto& [k, v] : spec.extra_defines) {
          NSString* nk = [NSString stringWithUTF8String:k.c_str()];
          NSString* nv = [NSString stringWithUTF8String:v.c_str()];
          if (nk != nil && nv != nil) {
            macros[nk] = nv;
          }
        }
        opts.preprocessorMacros = macros;
      }

      NSString* ns_src = [[NSString alloc] initWithBytes:expanded.data()
                                                  length:expanded.size()
                                                encoding:NSUTF8StringEncoding];
      if (ns_src == nil) {
        return "invalid_utf8_source: " + source_name;
      }

      NSError* compile_error = nil;
      library = [device_ newLibraryWithSource:ns_src options:opts error:&compile_error];
      if (library == nil) {
        std::string msg = compile_error != nil && compile_error.localizedDescription != nil
            ? compile_error.localizedDescription.UTF8String
            : "unknown_metal_compile_error";
        return "metal_compile_failed(" + source_name + "): " + msg;
      }
      compiled_new_lib = true;
    }

    NSString* ns_fn = [NSString stringWithUTF8String:spec.function_name.c_str()];
    if (ns_fn == nil) {
      return "invalid_function_name";
    }

    id<MTLFunction> fn = nil;
    if (spec.constants.empty()) {
      fn = [library newFunctionWithName:ns_fn];
      if (fn == nil) {
        return "metal_function_not_found: " + spec.function_name;
      }
    } else {
      MTLFunctionConstantValues* fcv = [[MTLFunctionConstantValues alloc] init];
      for (const auto& c : spec.constants) {
        switch (c.type) {
          case V3FunctionConstant::Type::kBool: {
            bool v = c.raw_bits != 0u;
            [fcv setConstantValue:&v type:MTLDataTypeBool atIndex:c.index];
            break;
          }
          case V3FunctionConstant::Type::kUInt32: {
            uint32_t v = c.raw_bits;
            [fcv setConstantValue:&v type:MTLDataTypeUInt atIndex:c.index];
            break;
          }
          case V3FunctionConstant::Type::kInt32: {
            int32_t v = static_cast<int32_t>(c.raw_bits);
            [fcv setConstantValue:&v type:MTLDataTypeInt atIndex:c.index];
            break;
          }
          case V3FunctionConstant::Type::kFloat: {
            float v = 0.0f;
            std::memcpy(&v, &c.raw_bits, sizeof(v));
            [fcv setConstantValue:&v type:MTLDataTypeFloat atIndex:c.index];
            break;
          }
          case V3FunctionConstant::Type::kUInt16: {
            uint16_t v = static_cast<uint16_t>(c.raw_bits & 0xFFFFu);
            [fcv setConstantValue:&v type:MTLDataTypeUShort atIndex:c.index];
            break;
          }
        }
      }
      NSError* fn_error = nil;
      fn = [library newFunctionWithName:ns_fn constantValues:fcv error:&fn_error];
      if (fn == nil) {
        std::string msg = fn_error != nil && fn_error.localizedDescription != nil
            ? fn_error.localizedDescription.UTF8String
            : "function_specialization_failed";
        return "metal_function_failed(" + spec.function_name + "): " + msg;
      }
    }

    NSError* pso_error = nil;
    // Bypass legacy recorder device hook so V3MetalRegistry owns PSO lifetime
    // and retire_model_pins() actually frees retired PSOs.
    id<MTLComputePipelineState> pso = create_unhooked_pipeline(device_, fn, &pso_error);
    if (pso == nil) {
      std::string msg = pso_error != nil && pso_error.localizedDescription != nil
          ? pso_error.localizedDescription.UTF8String
          : "pipeline_creation_failed";
      return "metal_pso_failed(" + spec.function_name + "): " + msg;
    }

    // Commit into bounded LRU caches under lock.
    std::lock_guard lock(mutex_);
    auto lib_it = libraries_.find(lib_key);
    if (lib_it == libraries_.end()) {
      lib_lru_.push_front(lib_key);
      LibraryEntry lentry;
      lentry.key = lib_key;
      lentry.source_hash = source_hash;
      lentry.chip_tier = tier;
      lentry.library = library;
      if (!spec.model_id.empty()) {
        lentry.owner_models.insert(spec.model_id);
      } else {
        lentry.unscoped = true;
      }
      lentry.lru_it = lib_lru_.begin();
      libraries_.emplace(lib_key, std::move(lentry));
      if (compiled_new_lib) {
        ++library_compile_count_;
      }
    } else {
      if (!spec.model_id.empty()) {
        lib_it->second.owner_models.insert(spec.model_id);
      } else {
        lib_it->second.unscoped = true;
      }
      lib_lru_.splice(lib_lru_.begin(), lib_lru_, lib_it->second.lru_it);
    }

    auto existing = pipelines_.find(pso_key);
    if (existing != pipelines_.end()) {
      // Another thread compiled the same key concurrently.
      PipelineEntry& entry = existing->second;
      if (!spec.model_id.empty()) {
        entry.owner_models.insert(spec.model_id);
      } else {
        entry.unscoped = true;
      }
      pso_lru_.splice(pso_lru_.begin(), pso_lru_, entry.lru_it);
      if (out != nullptr) {
        out->cache_key = entry.key;
        out->library_key = entry.library_key;
        out->source_hash = entry.source_hash;
        out->spec_key = entry.spec_key;
        out->function_name = entry.function_name;
        out->chip_tier = entry.chip_tier;
        out->pso = entry.pso;
        out->max_total_threads_per_threadgroup = entry.max_total_threads_per_threadgroup;
        out->thread_execution_width = entry.thread_execution_width;
        out->static_threadgroup_memory_length = entry.static_threadgroup_memory_length;
        out->cache_hit = true;
      }
      return "";
    }

    pso_lru_.push_front(pso_key);
    PipelineEntry pentry;
    pentry.key = pso_key;
    pentry.library_key = lib_key;
    pentry.source_hash = source_hash;
    pentry.spec_key = spec_key;
    pentry.function_name = spec.function_name;
    pentry.chip_tier = tier;
    pentry.pso = pso;
    pentry.max_total_threads_per_threadgroup = (uint32_t)pso.maxTotalThreadsPerThreadgroup;
    pentry.thread_execution_width = (uint32_t)pso.threadExecutionWidth;
    pentry.static_threadgroup_memory_length = (uint32_t)pso.staticThreadgroupMemoryLength;
    if (!spec.model_id.empty()) {
      pentry.owner_models.insert(spec.model_id);
    } else {
      pentry.unscoped = true;
    }
    pentry.lru_it = pso_lru_.begin();

    ++compile_count_;
    if (serving_mode_.load(std::memory_order_acquire)) {
      pipelines_created_while_serving_.fetch_add(1, std::memory_order_relaxed);
    }

    if (out != nullptr) {
      out->cache_key = pentry.key;
      out->library_key = pentry.library_key;
      out->source_hash = pentry.source_hash;
      out->spec_key = pentry.spec_key;
      out->function_name = pentry.function_name;
      out->chip_tier = pentry.chip_tier;
      out->pso = pentry.pso;
      out->max_total_threads_per_threadgroup = pentry.max_total_threads_per_threadgroup;
      out->thread_execution_width = pentry.thread_execution_width;
      out->static_threadgroup_memory_length = pentry.static_threadgroup_memory_length;
      out->cache_hit = false;
    }

    pipelines_.emplace(pso_key, std::move(pentry));
    evict_pipelines_if_needed_locked();
    evict_libraries_if_needed_locked();
  }
  return "";
}

bool V3MetalRegistry::get_pipeline(const std::string& cache_key, V3PipelineHandle* out) {
  std::lock_guard lock(mutex_);
  auto found = pipelines_.find(cache_key);
  if (found == pipelines_.end()) {
    return false;
  }
  PipelineEntry& entry = found->second;
  pso_lru_.splice(pso_lru_.begin(), pso_lru_, entry.lru_it);
  ++cache_hits_;
  if (out != nullptr) {
    out->cache_key = entry.key;
    out->library_key = entry.library_key;
    out->source_hash = entry.source_hash;
    out->spec_key = entry.spec_key;
    out->function_name = entry.function_name;
    out->chip_tier = entry.chip_tier;
    out->pso = entry.pso;
    out->max_total_threads_per_threadgroup = entry.max_total_threads_per_threadgroup;
    out->thread_execution_width = entry.thread_execution_width;
    out->static_threadgroup_memory_length = entry.static_threadgroup_memory_length;
    out->cache_hit = true;
  }
  return true;
}

bool V3MetalRegistry::has_pipeline(const std::string& cache_key) const {
  std::lock_guard lock(mutex_);
  return pipelines_.find(cache_key) != pipelines_.end();
}

size_t V3MetalRegistry::pin_buffer_for_model(const std::string& model_id, const mx::array& array) {
  std::lock_guard lock(mutex_);
  auto& vec = model_buffer_pins_[model_id];
  const void* ptr = array.buffer().ptr();
  for (const auto& existing : vec) {
    if (existing.buffer().ptr() == ptr && ptr != nullptr) {
      return vec.size();
    }
  }
  vec.push_back(array);
  return vec.size();
}

V3RetireResult V3MetalRegistry::retire_model_pins(const std::string& model_id) {
  V3RetireResult res;
  std::lock_guard lock(mutex_);
  @autoreleasepool {
    // 1. Release all wired buffer pins owned by this model_id.
    auto bit = model_buffer_pins_.find(model_id);
    if (bit != model_buffer_pins_.end()) {
      res.retired_buffer_pins = bit->second.size();
      model_buffer_pins_.erase(bit);
    }

    // 2. Evict all PSOs exclusively owned by retired models.
    for (auto it = pipelines_.begin(); it != pipelines_.end();) {
      PipelineEntry& entry = it->second;
      const size_t erased = entry.owner_models.erase(model_id);
      if (erased > 0 && entry.owner_models.empty() && !entry.unscoped) {
        pso_lru_.erase(entry.lru_it);
        it = pipelines_.erase(it);
        res.evicted_pipelines += 1;
      } else {
        ++it;
      }
    }

    // 3. Evict all libraries exclusively owned by retired models and no longer in use.
    for (auto it = libraries_.begin(); it != libraries_.end();) {
      LibraryEntry& entry = it->second;
      const size_t erased = entry.owner_models.erase(model_id);
      if (erased > 0 && entry.owner_models.empty() && !entry.unscoped &&
          !library_in_use_locked(entry.key)) {
        lib_lru_.erase(entry.lru_it);
        it = libraries_.erase(it);
        res.evicted_libraries += 1;
      } else {
        ++it;
      }
    }
  }
  return res;
}

V3RetireResult V3MetalRegistry::clear_all() {
  V3RetireResult res;
  std::lock_guard lock(mutex_);
  @autoreleasepool {
    res.evicted_pipelines = pipelines_.size();
    res.evicted_libraries = libraries_.size();
    for (const auto& [mid, vec] : model_buffer_pins_) {
      (void)mid;
      res.retired_buffer_pins += vec.size();
    }
    pipelines_.clear();
    pso_lru_.clear();
    libraries_.clear();
    lib_lru_.clear();
    model_buffer_pins_.clear();
  }
  return res;
}

V3RegistryStats V3MetalRegistry::stats() const {
  std::lock_guard lock(mutex_);
  V3RegistryStats s;
  s.cached_pipelines = pipelines_.size();
  s.cached_libraries = libraries_.size();
  for (const auto& [mid, vec] : model_buffer_pins_) {
    (void)mid;
    s.pinned_buffers += vec.size();
  }
  s.max_pipelines = max_pipelines_;
  s.max_libraries = max_libraries_;
  s.compile_count = compile_count_;
  s.library_compile_count = library_compile_count_;
  s.cache_hits = cache_hits_;
  s.evictions = evictions_;
  s.pipelines_created_while_serving = pipelines_created_while_serving_.load(std::memory_order_acquire);
  s.serving_mode = serving_mode_.load(std::memory_order_acquire);
  s.caps = caps_;
  return s;
}

}  // namespace mtplx_engine
