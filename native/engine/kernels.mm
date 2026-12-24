// Which pipeline is which kernel.
//
// MLX builds a compute pipeline from a Metal function and keeps only the
// pipeline.  A replay needs two more facts per pipeline: the function's name
// (for the census and the profile) and, for every buffer argument, whether the
// kernel can write through it (to tell an input from an output).  Both come
// from the moment the pipeline is created, so the device's pipeline-creation
// methods are wrapped: the wrapper asks Metal for the same pipeline with
// reflection switched on and files what it learns.  The pipeline MLX receives
// is the one Metal built; nothing about the kernel changes.

#import "engine.h"
#import "side_by_side.h"

#import <CoreFoundation/CoreFoundation.h>
#import <IOKit/IOKitLib.h>
#import <objc/message.h>
#import <objc/runtime.h>

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>

namespace mtplx_engine {

namespace {

std::shared_mutex g_mutex;
std::unordered_map<void*, KernelInfo*> g_by_pso;  // entries are never freed
std::vector<KernelInfo*> g_by_id;
std::atomic<uint64_t> g_pipelines_seen{0};

const MTLPipelineOption kReflect =
    MTLPipelineOptionBindingInfo | MTLPipelineOptionBufferTypeInfo;

// macOS 27 persistent compute pipeline constants (MTLPipeline.h).
// Resolved dynamically via respondsToSelector: + objc_msgSend so this unit
// compiles cleanly with -mmacosx-version-min=14.0 and older Xcode SDKs, and
// falls back gracefully on macOS 14-26 and Apple7/Apple8 (M1/M2) GPUs.
constexpr NSInteger kForwardProgressUsageSIMDGroupParallel = 2;
constexpr NSInteger kGPUFamilyApple9 = 1009;
constexpr NSInteger kGPUFamilyApple11 = 1011;
constexpr const char* kPersistentMoeKernelPrefix = "mtplx_moe_persistent_m27_";
constexpr const char* kMlxCustomPersistentMoeKernelPrefix =
    "custom_kernel_mtplx_moe_persistent_m27_";

bool env_flag_truthy(const char* name) {
  const char* raw = std::getenv(name);
  if (raw == nullptr || raw[0] == '\0') {
    return false;
  }
  return std::strcmp(raw, "1") == 0 || std::strcmp(raw, "true") == 0 ||
         std::strcmp(raw, "TRUE") == 0 || std::strcmp(raw, "yes") == 0 ||
         std::strcmp(raw, "on") == 0;
}

bool is_persistent_moe_function_name(NSString* name) {
  if (name == nil) {
    return false;
  }
  const char* utf8 = name.UTF8String;
  if (utf8 == nullptr) {
    return false;
  }
  return std::strncmp(utf8, kPersistentMoeKernelPrefix,
                      std::strlen(kPersistentMoeKernelPrefix)) == 0 ||
         std::strncmp(utf8, kMlxCustomPersistentMoeKernelPrefix,
                      std::strlen(kMlxCustomPersistentMoeKernelPrefix)) == 0;
}

bool probe_descriptor_persistent_selectors() {
  static const bool supported = []() {
    @autoreleasepool {
      // MTLComputePipelineDescriptor is a class cluster; probe a concrete
      // instance rather than class_getInstanceMethod on the abstract base class.
      MTLComputePipelineDescriptor* desc = [[MTLComputePipelineDescriptor alloc] init];
      if (desc == nil) {
        return false;
      }
      SEL set_fp = @selector(setForwardProgressUsage:);
      SEL set_opt = @selector(setOptimizeForPersistentKernel:);
      return [(id)desc respondsToSelector:set_fp] && [(id)desc respondsToSelector:set_opt];
    }
  }();
  return supported;
}

bool device_supports_family_raw(id<MTLDevice> device, NSInteger family) {
  if (device == nil) {
    return false;
  }
  SEL sel = @selector(supportsFamily:);
  if (![(id)device respondsToSelector:sel]) {
    return false;
  }
  return ((BOOL (*)(id, SEL, NSInteger))objc_msgSend)((id)device, sel, family) == YES;
}

uint32_t query_gpu_core_count_iokit_local() {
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

bool apply_persistent_flags_to_descriptor(
    MTLComputePipelineDescriptor* descriptor,
    id<MTLDevice> device,
    bool allow_occupancy_emulated,
    uint32_t required_threads) {
  if (descriptor == nil || device == nil) {
    return false;
  }
  if (!probe_descriptor_persistent_selectors()) {
    return false;
  }
  if (!device_supports_family_raw(device, kGPUFamilyApple9)) {
    return false;
  }
  bool has_hw_fp = false;
  SEL dev_fp_sel = NSSelectorFromString(@"supportsSIMDGroupParallelForwardProgress");
  if ([(id)device respondsToSelector:dev_fp_sel]) {
    has_hw_fp = ((BOOL (*)(id, SEL))objc_msgSend)((id)device, dev_fp_sel) == YES;
  } else {
    has_hw_fp = device_supports_family_raw(device, kGPUFamilyApple11);
  }
  if (!has_hw_fp && !allow_occupancy_emulated) {
    return false;
  }
  if (has_hw_fp) {
    SEL set_fp = @selector(setForwardProgressUsage:);
    if ([(id)descriptor respondsToSelector:set_fp]) {
      ((void (*)(id, SEL, NSInteger))objc_msgSend)(
          (id)descriptor, set_fp, kForwardProgressUsageSIMDGroupParallel);
    }
  }
  SEL set_opt = @selector(setOptimizeForPersistentKernel:);
  if ([(id)descriptor respondsToSelector:set_opt]) {
    ((void (*)(id, SEL, BOOL))objc_msgSend)((id)descriptor, set_opt, YES);
  }
  if (required_threads > 0) {
    SEL set_req = @selector(setRequiredThreadsPerThreadgroup:);
    if ([(id)descriptor respondsToSelector:set_req]) {
      ((void (*)(id, SEL, MTLSize))objc_msgSend)(
          (id)descriptor, set_req, MTLSizeMake(required_threads, 1, 1));
    }
  }
  return true;
}

typedef id (*NewWithFunctionFn)(id, SEL, id<MTLFunction>, NSError* __autoreleasing*)
    __attribute__((ns_returns_retained));
typedef id (*NewWithFunctionOptionsFn)(
    id,
    SEL,
    id<MTLFunction>,
    MTLPipelineOption,
    MTLComputePipelineReflection* __autoreleasing*,
    NSError* __autoreleasing*) __attribute__((ns_returns_retained));
typedef id (*NewWithDescriptorFn)(
    id,
    SEL,
    MTLComputePipelineDescriptor*,
    MTLPipelineOption,
    MTLComputePipelineReflection* __autoreleasing*,
    NSError* __autoreleasing*) __attribute__((ns_returns_retained));

typedef id (*NewLibraryFn)(id, SEL, NSString*, MTLCompileOptions*, NSError* __autoreleasing*)
    __attribute__((ns_returns_retained));

NewLibraryFn g_orig_library = nullptr;
NewWithFunctionFn g_orig_with_function = nullptr;
NewWithFunctionOptionsFn g_orig_with_function_options = nullptr;
NewWithDescriptorFn g_orig_with_descriptor = nullptr;
Class g_device_class = Nil;

void read_reflection(KernelInfo* info, MTLComputePipelineReflection* reflection) {
  if (reflection == nil) {
    return;
  }
  for (id<MTLBinding> binding in reflection.bindings) {
    if (!binding.isUsed) {
      continue;
    }
    NSUInteger index = binding.index;
    switch (binding.type) {
      case MTLBindingTypeBuffer:
        if (index >= (NSUInteger)kMaxSlots) {
          info->problem = "buffer_index_out_of_range";
          break;
        }
        info->kind[index] = 1;
        info->access[index] = binding.access == MTLBindingAccessReadOnly ? 'r' : 'w';
        break;
      case MTLBindingTypeThreadgroupMemory:
        if (index >= (NSUInteger)kMaxSlots) {
          info->problem = "threadgroup_index_out_of_range";
          break;
        }
        info->kind[index] = 2;
        break;
      default:
        // Textures, samplers, function tables, acceleration structures: MLX's
        // kernels use none, and a replay does not carry them.
        info->problem = "non_buffer_argument";
        break;
    }
  }
  info->reflected = true;
}

KernelInfo* file_pipeline(
    id<MTLComputePipelineState> pso,
    NSString* name,
    MTLComputePipelineReflection* reflection) {
  void* key = (__bridge void*)pso;
  std::unique_lock lock(g_mutex);
  auto found = g_by_pso.find(key);
  if (found != g_by_pso.end()) {
    KernelInfo* info = found->second;
    if (!info->reflected && reflection != nil) {
      read_reflection(info, reflection);
    }
    if (info->name.empty() && name != nil) {
      info->name = name.UTF8String;
    }
    return info;
  }
  auto* info = new KernelInfo();
  info->handle = (int)g_by_id.size();
  info->pso = pso;
  if (name != nil) {
    info->name = name.UTF8String;
  }
  read_reflection(info, reflection);
  g_by_pso.emplace(key, info);
  g_by_id.push_back(info);
  return info;
}

__attribute__((ns_returns_retained)) id hook_with_function(
    id device,
    SEL,
    id<MTLFunction> function,
    NSError* __autoreleasing* error) {
  MTLComputePipelineReflection* reflection = nil;
  id pso = nil;
  if (is_persistent_moe_function_name(function.name) &&
      env_flag_truthy("MTPLX_MOE_PERSISTENT_M27") &&
      g_orig_with_descriptor != nullptr) {
    MTLComputePipelineDescriptor* desc = [[MTLComputePipelineDescriptor alloc] init];
    desc.computeFunction = function;
    const bool allow_emulated = env_flag_truthy("MTPLX_MOE_PERSISTENT_M27_EMULATED");
    if (apply_persistent_flags_to_descriptor(
            desc, (id<MTLDevice>)device, allow_emulated, 128u)) {
      NSError* desc_err = nil;
      pso = g_orig_with_descriptor(
          device,
          @selector(newComputePipelineStateWithDescriptor:options:reflection:error:),
          desc,
          kReflect,
          &reflection,
          &desc_err);
      if (pso == nil) {
        if (error != nullptr) {
          *error = desc_err;
        }
        return nil;
      }
    }
  }
  if (pso == nil) {
    pso = g_orig_with_function_options(
        device,
        @selector(newComputePipelineStateWithFunction:options:reflection:error:),
        function,
        kReflect,
        &reflection,
        error);
  }
  if (pso != nil) {
    g_pipelines_seen.fetch_add(1, std::memory_order_relaxed);
    file_pipeline(pso, function.name, reflection);
  }
  return pso;
}

__attribute__((ns_returns_retained)) id hook_with_function_options(
    id device,
    SEL sel,
    id<MTLFunction> function,
    MTLPipelineOption options,
    MTLComputePipelineReflection* __autoreleasing* reflection_out,
    NSError* __autoreleasing* error) {
  MTLComputePipelineReflection* reflection = nil;
  id pso = nil;
  if (is_persistent_moe_function_name(function.name) &&
      env_flag_truthy("MTPLX_MOE_PERSISTENT_M27") &&
      g_orig_with_descriptor != nullptr) {
    MTLComputePipelineDescriptor* desc = [[MTLComputePipelineDescriptor alloc] init];
    desc.computeFunction = function;
    const bool allow_emulated = env_flag_truthy("MTPLX_MOE_PERSISTENT_M27_EMULATED");
    if (apply_persistent_flags_to_descriptor(
            desc, (id<MTLDevice>)device, allow_emulated, 128u)) {
      NSError* desc_err = nil;
      pso = g_orig_with_descriptor(
          device,
          @selector(newComputePipelineStateWithDescriptor:options:reflection:error:),
          desc,
          options | kReflect,
          &reflection,
          &desc_err);
      if (pso == nil) {
        if (error != nullptr) {
          *error = desc_err;
        }
        if (reflection_out != nullptr) {
          *reflection_out = nil;
        }
        return nil;
      }
    }
  }
  if (pso == nil) {
    pso = g_orig_with_function_options(
        device, sel, function, options | kReflect, &reflection, error);
  }
  if (pso != nil) {
    g_pipelines_seen.fetch_add(1, std::memory_order_relaxed);
    file_pipeline(pso, function.name, reflection);
  }
  if (reflection_out != nullptr) {
    *reflection_out = reflection;
  }
  return pso;
}

__attribute__((ns_returns_retained)) id hook_with_descriptor(
    id device,
    SEL sel,
    MTLComputePipelineDescriptor* descriptor,
    MTLPipelineOption options,
    MTLComputePipelineReflection* __autoreleasing* reflection_out,
    NSError* __autoreleasing* error) {
  if (descriptor != nil &&
      is_persistent_moe_function_name(descriptor.computeFunction.name) &&
      env_flag_truthy("MTPLX_MOE_PERSISTENT_M27")) {
    const bool allow_emulated = env_flag_truthy("MTPLX_MOE_PERSISTENT_M27_EMULATED");
    apply_persistent_flags_to_descriptor(
        descriptor, (id<MTLDevice>)device, allow_emulated, 128u);
  }
  MTLComputePipelineReflection* reflection = nil;
  id pso = g_orig_with_descriptor(
      device, sel, descriptor, options | kReflect, &reflection, error);
  if (pso != nil) {
    g_pipelines_seen.fetch_add(1, std::memory_order_relaxed);
    file_pipeline(pso, descriptor.computeFunction.name, reflection);
  }
  if (reflection_out != nullptr) {
    *reflection_out = reflection;
  }
  return pso;
}

__attribute__((ns_returns_retained)) id hook_library(
    id device,
    SEL sel,
    NSString* text,
    MTLCompileOptions* options,
    NSError* __autoreleasing* error) {
  if (text_only(text)) {
    return nil;
  }
  const CFAbsoluteTime began = CFAbsoluteTimeGetCurrent();
  id made = g_orig_library(device, sel, text, options, error);
  note_library(text, options, CFAbsoluteTimeGetCurrent() - began);
  return made;
}

IMP swap(Class cls, SEL sel, IMP replacement) {
  Method method = class_getInstanceMethod(cls, sel);
  if (method == nullptr) {
    return nullptr;
  }
  IMP original = method_getImplementation(method);
  class_replaceMethod(cls, sel, replacement, method_getTypeEncoding(method));
  return original;
}

}  // namespace

std::string install_device_hooks(id<MTLDevice> device) {
  static std::mutex once;
  std::lock_guard lock(once);
  Class cls = object_getClass(device);
  if (g_device_class == cls) {
    return "";
  }
  if (g_device_class != Nil) {
    return "second_device_class";
  }
  SEL with_function = @selector(newComputePipelineStateWithFunction:error:);
  SEL with_function_options =
      @selector(newComputePipelineStateWithFunction:options:reflection:error:);
  SEL with_descriptor =
      @selector(newComputePipelineStateWithDescriptor:options:reflection:error:);
  if (!class_getInstanceMethod(cls, with_function) ||
      !class_getInstanceMethod(cls, with_function_options) ||
      !class_getInstanceMethod(cls, with_descriptor)) {
    return "device_class_lacks_pipeline_methods";
  }
  // The originals must be in place before any wrapper can run.
  g_orig_with_function_options = (NewWithFunctionOptionsFn)method_getImplementation(
      class_getInstanceMethod(cls, with_function_options));
  g_orig_with_descriptor = (NewWithDescriptorFn)method_getImplementation(
      class_getInstanceMethod(cls, with_descriptor));
  g_orig_with_function = (NewWithFunctionFn)method_getImplementation(
      class_getInstanceMethod(cls, with_function));
  swap(cls, with_function_options, (IMP)hook_with_function_options);
  swap(cls, with_descriptor, (IMP)hook_with_descriptor);
  swap(cls, with_function, (IMP)hook_with_function);
  SEL library = @selector(newLibraryWithSource:options:error:);
  if (Method method = class_getInstanceMethod(cls, library)) {
    g_orig_library = (NewLibraryFn)method_getImplementation(method);
    swap(cls, library, (IMP)hook_library);
  }
  g_device_class = cls;
  return "";
}

std::string device_class_name() {
  return g_device_class ? class_getName(g_device_class) : "";
}

KernelInfo* kernel_for_pipeline(void* pso) {
  {
    std::shared_lock lock(g_mutex);
    auto found = g_by_pso.find(pso);
    if (found != g_by_pso.end()) {
      return found->second;
    }
  }
  // Created before the hooks.  Newer systems keep reflection on the pipeline
  // when it was built with it; otherwise the arguments stay unknown and a
  // program that launches this kernel is refused.  Reached from Python (a
  // trace's export), which has no autorelease pool: the label and the
  // reflection come back autoreleased.
  @autoreleasepool {
    id<MTLComputePipelineState> state = (__bridge id<MTLComputePipelineState>)pso;
    MTLComputePipelineReflection* reflection = nil;
    if (@available(macOS 26.0, *)) {
#if defined(__MAC_26_0) && __MAC_OS_X_VERSION_MAX_ALLOWED >= __MAC_26_0
      reflection = state.reflection;
#else
      // Built with an SDK older than macOS 26 (a source install with older
      // Xcode tools): the property is not declared there, so the same getter
      // is called by name, and only where the running system has it.
      SEL getter = NSSelectorFromString(@"reflection");
      if ([(id)state respondsToSelector:getter]) {
        reflection = ((MTLComputePipelineReflection * (*)(id, SEL)) objc_msgSend)((id)state, getter);
      }
#endif
    }
    return file_pipeline(state, state.label, reflection);
  }
}

KernelInfo* kernel_by_id(int kernel_id) {
  std::shared_lock lock(g_mutex);
  if (kernel_id < 0 || kernel_id >= (int)g_by_id.size()) {
    return nullptr;
  }
  return g_by_id[(size_t)kernel_id];
}

int kernel_count() {
  std::shared_lock lock(g_mutex);
  return (int)g_by_id.size();
}

uint64_t pipelines_seen() {
  return g_pipelines_seen.load(std::memory_order_relaxed);
}

id<MTLComputePipelineState> create_unhooked_pipeline(
    id<MTLDevice> device,
    id<MTLFunction> fn,
    NSError* __autoreleasing* error) {
  if (device == nil || fn == nil) {
    return nil;
  }
  if (g_orig_with_function != nullptr && object_getClass(device) == g_device_class) {
    return g_orig_with_function(
        device, @selector(newComputePipelineStateWithFunction:error:), fn, error);
  }
  return [device newComputePipelineStateWithFunction:fn error:error];
}

id<MTLLibrary> create_unhooked_library(
    id<MTLDevice> device,
    NSString* text,
    MTLCompileOptions* options,
    NSError* __autoreleasing* error) {
  if (g_orig_library == nullptr || object_getClass(device) != g_device_class) {
    return [device newLibraryWithSource:text options:options error:error];
  }
  return g_orig_library(device, @selector(newLibraryWithSource:options:error:), text, options, error);
}

bool persistent_pipeline_descriptor_supported() {
  static const bool supported = probe_descriptor_persistent_selectors();
  return supported;
}

bool forward_progress_simdgroup_parallel_available(id<MTLDevice> device) {
  if (device == nil || !persistent_pipeline_descriptor_supported()) {
    return false;
  }
  if (!device_supports_family_raw(device, kGPUFamilyApple9)) {
    return false;
  }
  SEL dev_fp_sel = NSSelectorFromString(@"supportsSIMDGroupParallelForwardProgress");
  if ([(id)device respondsToSelector:dev_fp_sel]) {
    return ((BOOL (*)(id, SEL))objc_msgSend)((id)device, dev_fp_sel) == YES;
  }
  return device_supports_family_raw(device, kGPUFamilyApple11);
}

bool configure_persistent_pipeline_descriptor(
    MTLComputePipelineDescriptor* descriptor,
    id<MTLDevice> device,
    bool allow_occupancy_emulated,
    uint32_t required_threads) {
  return apply_persistent_flags_to_descriptor(
      descriptor, device, allow_occupancy_emulated, required_threads);
}

uint32_t recommended_persistent_threadgroups(
    id<MTLComputePipelineState> pso,
    MTLSize threads_per_threadgroup,
    uint32_t fallback_max) {
  if (pso == nil) {
    return fallback_max;
  }
  SEL sel = @selector(recommendedPersistentThreadgroupsPerGridForThreadsPerThreadgroup:);
  if (![(id)pso respondsToSelector:sel]) {
    return fallback_max;
  }
  NSUInteger rec = ((NSUInteger (*)(id, SEL, MTLSize))objc_msgSend)(
      (id)pso, sel, threads_per_threadgroup);
  if (rec == 0) {
    return fallback_max;
  }
  const uint32_t clamped = rec > UINT32_MAX ? UINT32_MAX : static_cast<uint32_t>(rec);
  return (fallback_max > 0 && clamped > fallback_max) ? fallback_max : clamped;
}

id<MTLComputePipelineState> create_unhooked_persistent_pipeline(
    id<MTLDevice> device,
    id<MTLFunction> fn,
    bool allow_occupancy_emulated,
    uint32_t required_threads,
    NSError* __autoreleasing* error) {
  if (device == nil || fn == nil) {
    return nil;
  }
  MTLComputePipelineDescriptor* desc = [[MTLComputePipelineDescriptor alloc] init];
  desc.computeFunction = fn;
  if (!apply_persistent_flags_to_descriptor(
          desc, device, allow_occupancy_emulated, required_threads)) {
    return nil;
  }
  MTLComputePipelineReflection* unused_reflection = nil;
  if (g_orig_with_descriptor != nullptr && object_getClass(device) == g_device_class) {
    return g_orig_with_descriptor(
        device,
        @selector(newComputePipelineStateWithDescriptor:options:reflection:error:),
        desc,
        MTLPipelineOptionNone,
        &unused_reflection,
        error);
  }
  return [device newComputePipelineStateWithDescriptor:desc
                                               options:MTLPipelineOptionNone
                                            reflection:&unused_reflection
                                                 error:error];
}

}  // namespace mtplx_engine

extern "C" {

__attribute__((visibility("default"))) int mtplx_m27_persistent_descriptor_supported() {
  return mtplx_engine::persistent_pipeline_descriptor_supported() ? 1 : 0;
}

__attribute__((visibility("default"))) int mtplx_m27_forward_progress_available(void* mtl_device) {
  if (mtl_device == nullptr) {
    return 0;
  }
  id<MTLDevice> device = (__bridge id<MTLDevice>)mtl_device;
  return mtplx_engine::forward_progress_simdgroup_parallel_available(device) ? 1 : 0;
}

__attribute__((visibility("default"))) uint32_t mtplx_m27_gpu_core_count() {
  return mtplx_engine::query_gpu_core_count_iokit_local();
}

__attribute__((visibility("default"))) int mtplx_m27_apply_persistent_flags(
    void* mtl_descriptor,
    void* mtl_device,
    int allow_occupancy_emulated,
    uint32_t required_threads) {
  if (mtl_descriptor == nullptr || mtl_device == nullptr) {
    return 0;
  }
  MTLComputePipelineDescriptor* desc = (__bridge MTLComputePipelineDescriptor*)mtl_descriptor;
  id<MTLDevice> device = (__bridge id<MTLDevice>)mtl_device;
  return mtplx_engine::configure_persistent_pipeline_descriptor(
             desc, device, allow_occupancy_emulated != 0, required_threads)
             ? 1
             : 0;
}

}  // extern "C"
