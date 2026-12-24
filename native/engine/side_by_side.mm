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
#include <typeinfo>
#include <unordered_set>

#include "mlx/backend/metal/device.h"
#include "mlx/fast_primitives.h"
#include "mlx/primitives.h"

namespace mtplx_engine {

namespace {

namespace mx = mlx::core;

struct Kernel {
  std::string name;  // empty: every kernel in the text
  std::string text;  // as MLX hands it to Metal, without the front it puts before every kernel
  int math_mode;
  size_t hash = 0;  // of the text
};

// Set on a thread that asks MLX for the text of a fused kernel: Metal answers "cannot build" at once.
thread_local std::string* t_text_only = nullptr;

std::mutex g_mutex;
std::condition_variable g_built;
std::deque<Kernel> g_waiting;
int g_workers = 0;
constexpr double kFoundWithin = 0.02;  // seconds: macOS finds a kernel in under 1 ms and builds one in 40 or more
std::unordered_set<size_t> g_known;  // texts handed over, or built by MLX in this process
std::unordered_set<size_t> g_pending;  // of those, the ones not built yet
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

// What MLX itself wrote into ``text``, or null when the text is not one of MLX's. MLX makes its strings byte
// by byte ("ASCII"), so its bytes come back as Latin-1.
const char* without_preamble(NSString* text) {
  const std::string& front = preamble();
  const char* whole = [text cStringUsingEncoding:NSISOLatin1StringEncoding];
  const bool own = whole != nullptr && !front.empty() && std::strncmp(whole, front.c_str(), front.size()) == 0;
  return own ? whole + front.size() : nullptr;
}

bool build(id<MTLDevice> device, const Kernel& kernel, MTLCompileOptions* options) {
  @autoreleasepool {
    if (@available(macOS 15.0, *)) {
      options.mathMode = (MTLMathMode)kernel.math_mode;
    }
    NSString* text = [NSString stringWithCString:(preamble() + kernel.text).c_str()
                                        encoding:NSASCIIStringEncoding];
    NSError* error = nil;
    id<MTLLibrary> library =
        text ? create_unhooked_library(device, text, options, &error) : nil;
    // Of a fused kernel's twenty forms a step runs one or two, and MLX builds those from the library in a few ms.
    if (kernel.name.empty()) {
      return library != nil;
    }
    id<MTLFunction> function =
        [library newFunctionWithName:[NSString stringWithUTF8String:kernel.name.c_str()]];
    return create_unhooked_pipeline(device, function, &error) != nil;
  }
}

// The text MLX would build for a run of elementwise operations it has fused. It writes the text only when
// the kernel is launched, so this asks for the launch and has Metal refuse the text: MLX gives up before it
// has touched an array (the first thing ``Compiled::eval_gpu`` does is look for its library).
std::string fused_text(mx::Compiled& kernel) {
  std::string text;
  struct Missing {};
  try {
    mx::metal::device(kernel.stream().device).get_library(kernel.lib_name(), []() -> std::string { throw Missing(); });
    return text;  // MLX has it
  } catch (const Missing&) {
  }
  std::vector<mx::array> nothing;
  t_text_only = &text;
  try {
    kernel.eval_gpu(nothing, nothing);
  } catch (...) {
  }
  t_text_only = nullptr;
  return text;
}

void work(id<MTLDevice> device) {
  std::unique_lock lock(g_mutex);
  while (!g_waiting.empty()) {
    const Kernel kernel = std::move(g_waiting.front());
    g_waiting.pop_front();
    MTLCompileOptions* options = [g_options copy];
    lock.unlock();
    const bool built = build(device, kernel, options);
    lock.lock();
    g_pending.erase(kernel.hash);
    ++(built ? g_count.built : g_count.refused);
    g_built.notify_all();
  }
  --g_workers;
}

std::vector<Kernel> kernels_of(const std::vector<mx::array>& outputs) {
  std::vector<Kernel> kernels;
  std::unordered_set<std::string> names;  // forty layers ask for the same ones
  std::unordered_set<std::uintptr_t> met;
  std::vector<mx::array> next(outputs);
  while (!next.empty()) {
    const mx::array a = std::move(next.back());
    next.pop_back();
    if (!a.has_primitive() || a.status() != mx::array::Status::unscheduled ||
        !met.insert(a.id()).second) {
      continue;
    }
    mx::Primitive& launch = a.primitive();
    if (met.insert(a.primitive_id()).second && launch.stream().device == mx::Device::gpu) {
      if (std::strcmp(launch.name(), "CustomKernel") == 0) {
        auto state = static_cast<const mx::fast::CustomKernel&>(launch).state();
        const bool shipped = std::get<8>(state);  // compiled beforehand
        if (!shipped && names.insert(std::get<0>(state)).second) {
          kernels.push_back({std::get<0>(state), std::move(std::get<1>(state)), std::get<10>(state)});
        }
      } else if (typeid(launch) == typeid(mx::Compiled)) {
        auto& fused = static_cast<mx::Compiled&>(launch);
        if (names.insert(fused.lib_name()).second) {
          kernels.push_back({"", fused_text(fused), 0});
        }
      }
    }
    next.insert(next.end(), a.inputs().begin(), a.inputs().end());
  }
  return kernels;
}

}  // namespace

bool text_only(NSString* text) {
  if (t_text_only == nullptr) {
    return false;
  }
  if (const char* own = without_preamble(text)) {
    *t_text_only = own;
  }
  return true;
}

void note_library(NSString* text, MTLCompileOptions* options, double seconds) {
  const char* own = without_preamble(text);
  if (own == nullptr) {
    return;
  }
  const size_t hash = std::hash<std::string>{}(own);
  std::lock_guard lock(g_mutex);
  if (g_options == nil) {
    g_options = [options copy];
  }
  g_count.met += !g_known.insert(hash).second;
  g_count.new_to_mac += seconds > kFoundWithin;
}

int build_side_by_side(const std::vector<mlx::core::array>& outputs, double wait_s) {
  {
    std::lock_guard lock(g_mutex);
    if (g_options == nil) {
      return 0;  // no kernel of MLX's has come through ``note_library`` yet: how it asks is not known
    }
  }
  std::vector<Kernel> kernels = kernels_of(outputs);
  id<MTLDevice> device = (__bridge id<MTLDevice>)mx::metal::device(mx::Device::gpu).mtl_device();
  std::unordered_set<size_t> mine;
  std::unique_lock lock(g_mutex);
  for (Kernel& kernel : kernels) {
    const size_t hash = kernel.hash = std::hash<std::string>{}(kernel.text);
    if (!kernel.text.empty() && g_known.insert(hash).second) {
      g_pending.insert(hash);
      g_waiting.push_back(std::move(kernel));
      ++g_count.asked;
    }
    if (g_pending.count(hash)) {
      mine.insert(hash);
    }
  }
  if (wait_s > 0) {  // somebody stands still for these: they go before what was handed over for later
    std::stable_partition(g_waiting.begin(), g_waiting.end(), [&](const Kernel& kernel) {
      return mine.count(kernel.hash) > 0;
    });
  }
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
  const auto left = [&] {
    return (int)std::count_if(mine.begin(), mine.end(), [](size_t hash) { return g_pending.count(hash) > 0; });
  };
  g_built.wait_for(lock, std::chrono::duration<double>(std::max(0.0, wait_s)), [&] { return left() == 0; });
  return left();
}

bool side_by_side_done(double wait_s) {
  std::unique_lock lock(g_mutex);
  return g_built.wait_for(lock, std::chrono::duration<double>(std::max(0.0, wait_s)), [] {
    return g_pending.empty();
  });
}

SideBySide side_by_side_count() {
  std::lock_guard lock(g_mutex);
  SideBySide count = g_count;
  count.waiting = (int)g_pending.size();
  return count;
}

}  // namespace mtplx_engine
