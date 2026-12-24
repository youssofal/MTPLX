// Builds the Metal kernels an unevaluated graph will ask for on several threads, before MLX asks for them.

#pragma once

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <vector>

#include "mlx/array.h"

namespace mtplx_engine {

struct SideBySide {
  int asked = 0;    // kernels handed to macOS
  int built = 0;
  int refused = 0;  // macOS could not build the text
  int met = 0;      // MLX asked for one of them afterwards
  int waiting = 0;  // not built yet
  int new_to_mac = 0;  // kernels MLX built itself that macOS had not kept from an earlier start
};

// Hands over every kernel `outputs` still have to launch and this process does not know, and waits for
// them at most `wait_s` seconds. Returns how many are not built yet: those go on in the background.
int build_side_by_side(const std::vector<mlx::core::array>& outputs, double wait_s);
// Waits at most `wait_s` seconds for everything that was handed over. True when nothing is left.
bool side_by_side_done(double wait_s);
SideBySide side_by_side_count();
// Whether this thread only wants to read ``text``, which was then kept: Metal is not asked to build it.
bool text_only(NSString* text);
// Every library this process asked Metal for passes here (kernels.mm): what MLX built needs no building.
void note_library(NSString* text, MTLCompileOptions* options, double seconds);

}  // namespace mtplx_engine
