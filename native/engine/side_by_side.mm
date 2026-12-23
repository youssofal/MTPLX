// Kernels a step is about to ask for, built side by side.
//
// MLX builds a Metal kernel when a launch first needs it: one after another, on the thread that
// computes. On a Mac that meets a version for the first time that is 60 to 400 ms a kernel, and a new
// step has a dozen of them or more, so everybody who writes stood still for seconds. macOS keeps what a
// process built and finds it again by its text. So the kernels an unevaluated graph names are handed to
// macOS on several threads; MLX asks for each one later, with its own text, and has it at once.
// Nothing built here is ever run.

#import "side_by_side.h"

#import "engine.h"

#include <dlfcn.h>
#include <mach-o/getsect.h>
#include <mach-o/loader.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <functional>
#include <mutex>
#include <unordered_set>

#include "mlx/backend/metal/device.h"
#include "mlx/fast_primitives.h"

namespace mtplx_engine {

namespace {

namespace mx = mlx::core;

struct Kernel {
  std::string name;
  std::string text;
  int math_mode;
};

std::mutex g_mutex;
std::condition_variable g_built;
std::deque<Kernel> g_waiting;
int g_building = 0;
int g_workers = 0;
constexpr double kFoundWithin = 0.02;  // seconds: macOS finds a kernel in under 1 ms and builds one in 40 or more
std::unordered_set<size_t> g_known;  // hashes of the texts handed over, or built by MLX in this process
SideBySide g_count;
MTLCompileOptions* g_options = nil;  // as MLX asks for its kernels

// What MLX puts in front of every kernel's text: a constant in its library.
const std::string& preamble() {
  static const std::string text = [] {
    std::string found;
    Dl_info info;
    unsigned long size = 0;
    if (dladdr(reinterpret_cast<const void*>(&mx::metal::device), &info) == 0) {
      return found;
    }
    const char* data = reinterpret_cast<const char*>(getsectiondata(
        static_cast<const mach_header_64*>(info.dli_fbase), "__TEXT", "__cstring", &size));
    static constexpr char kMark[] = "mlx/backend/metal/kernels/utils.h";
    const char* at =
        data ? static_cast<const char*>(memmem(data, size, kMark, sizeof(kMark) - 1)) : nullptr;
    if (at != nullptr) {
      while (at > data && at[-1] != '\0') {
        --at;
      }
      found.assign(at, strnlen(at, (size_t)(data + size - at)));
    }
    return found;
  }();
  return text;
}

bool build(id<MTLDevice> device, const Kernel& kernel, MTLCompileOptions* options) {
  @autoreleasepool {
    if (@available(macOS 15.0, *)) {
      options.mathMode = (MTLMathMode)kernel.math_mode;
    }
    NSString* text = [NSString stringWithCString:kernel.text.c_str() encoding:NSASCIIStringEncoding];
    NSError* error = nil;
    id<MTLLibrary> library =
        text ? create_unhooked_library(device, text, options, &error) : nil;
    id<MTLFunction> function =
        [library newFunctionWithName:[NSString stringWithUTF8String:kernel.name.c_str()]];
    return create_unhooked_pipeline(device, function, &error) != nil;
  }
}

void work(id<MTLDevice> device) {
  std::unique_lock lock(g_mutex);
  while (!g_waiting.empty()) {
    Kernel kernel = std::move(g_waiting.front());
    g_waiting.pop_front();
    ++g_building;
    MTLCompileOptions* options = [g_options copy];
    lock.unlock();
    const bool built = build(device, kernel, options);
    lock.lock();
    --g_building;
    ++(built ? g_count.built : g_count.refused);
    g_built.notify_all();
  }
  --g_workers;
}

std::vector<Kernel> kernels_of(const std::vector<mx::array>& outputs) {
  std::vector<Kernel> kernels;
  std::unordered_set<std::uintptr_t> met;
  std::vector<mx::array> next(outputs);
  while (!next.empty()) {
    const mx::array a = std::move(next.back());
    next.pop_back();
    if (!a.has_primitive() || a.status() != mx::array::Status::unscheduled ||
        !met.insert(a.id()).second) {
      continue;
    }
    if (std::strcmp(a.primitive().name(), "CustomKernel") == 0 && met.insert(a.primitive_id()).second) {
      const auto state = static_cast<const mx::fast::CustomKernel&>(a.primitive()).state();
      if (!std::get<8>(state)) {  // compiled beforehand: nothing to build
        kernels.push_back({std::get<0>(state), std::get<1>(state), std::get<10>(state)});
      }
    }
    next.insert(next.end(), a.inputs().begin(), a.inputs().end());
  }
  return kernels;
}

}  // namespace

void note_library(NSString* text, MTLCompileOptions* options, double seconds) {
  const std::string& front = preamble();
  const char* whole = text.UTF8String;
  if (whole == nullptr || front.empty() || std::strncmp(whole, front.c_str(), front.size()) != 0) {
    return;  // not one of MLX's
  }
  const size_t hash = std::hash<std::string>{}(whole + front.size());
  std::lock_guard lock(g_mutex);
  if (g_options == nil) {
    g_options = [options copy];
  }
  g_count.met += !g_known.insert(hash).second;
  g_count.new_to_mac += seconds > kFoundWithin;
}

int build_side_by_side(const std::vector<mlx::core::array>& outputs) {
  std::vector<Kernel> kernels = kernels_of(outputs);
  if (kernels.empty() || preamble().empty()) {
    return 0;
  }
  id<MTLDevice> device = (__bridge id<MTLDevice>)mx::metal::device(mx::Device::gpu).mtl_device();
  std::lock_guard lock(g_mutex);
  if (g_options == nil) {
    return 0;  // MLX has built nothing yet, so how it asks is not known
  }
  int handed = 0;
  for (Kernel& kernel : kernels) {
    if (g_known.insert(std::hash<std::string>{}(kernel.text)).second) {
      kernel.text.insert(0, preamble());
      g_waiting.push_back(std::move(kernel));
      ++handed;
    }
  }
  g_count.asked += handed;
  int threads = 8;
  if (@available(macOS 13.3, *)) {
    device.shouldMaximizeConcurrentCompilation = YES;
    threads = std::min(threads, std::max(1, (int)device.maximumConcurrentCompilationTaskCount));
  }
  for (; g_workers < std::min(threads, (int)g_waiting.size()); ++g_workers) {
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
      work(device);
    });
  }
  return handed;
}

bool side_by_side_done(double wait_s) {
  std::unique_lock lock(g_mutex);
  return g_built.wait_for(lock, std::chrono::duration<double>(std::max(0.0, wait_s)), [] {
    return g_waiting.empty() && g_building == 0;
  });
}

SideBySide side_by_side_count() {
  std::lock_guard lock(g_mutex);
  SideBySide count = g_count;
  count.waiting = (int)g_waiting.size() + g_building;
  return count;
}

}  // namespace mtplx_engine
