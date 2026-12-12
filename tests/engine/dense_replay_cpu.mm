// The production loop with CPU arrays and deterministic device reads. Link
// against libmlx alone, so a Python call in the recurrence cannot link.
#import "dense_replay.h"
#include "mlx/device.h"
#include <cassert>
#include <cstdio>
#include <numeric>

using namespace mtplx_engine;
using namespace mtplx_engine::dense;

struct Graph {
  std::vector<ArraySpec> inputs = std::vector<ArraySpec>(11);
  std::vector<ArraySpec> outputs = std::vector<ArraySpec>(23);
  std::vector<int> clobbered_inputs{2, 3, 8};
  Graph() {
    outputs[5].alias_input = 2;
    outputs[6].alias_input = 3;
    outputs[7].alias_input = 8;
  }
};

struct Rows {
  int calls = 0, bad_round = -1;
  bool stop_first = false;
  RunStats last() { return {.launches = 2, .command_buffers = 1}; }

  std::string run(Graph& graph, const Inputs& in, std::vector<mx::array>* out, const RunOptions&) {
    // The first two rounds reject at positions 0 and 1. The third takes
    // the bonus. Both the absolute and image-shifted positions must follow.
    const int consumed[] = {0, 1, 3};
    const int used[] = {0, 5, 11};
    const int accept[] = {0, 1, 3};
    int i = calls++;
    assert(i < 3);
    auto at = [&](int j) { return *read<int32_t>(*in.at(j), 1); };
    assert(at(0) == 50 + i && at(1) == 10 + i);
    assert(at(4) == 70 + consumed[i] && at(5) == 60 + consumed[i] && at(6) == -10);
    assert(at(9) == 170 + consumed[i] && at(10) == 90 + i);
    assert(in[2]->is_donatable() && in[3]->is_donatable() && in[8]->is_donatable());
    const float* u = read<float>(*in[7], 7);
    for (int j = 0; j < 7; ++j) assert(u[j] == float((used[i] + j + 1) / 64.));
    int n = stop_first ? 1 : accept[i], anchor = 11 + i;
    out->emplace_back(mx::array({0, 1, 2}));
    out->emplace_back(n);
    out->emplace_back(i == bad_round ? -1 : anchor);
    out->emplace_back(51 + i);
    out->emplace_back(-1);
    for (int slot : {2, 3, 8}) {
      if (graph.outputs[out->size()].alias_input == slot) {
        out->push_back(*in[slot]);
      } else {
        // The recorded graph moved this bank, then reused its old storage.
        out->emplace_back(at(slot));
        auto scratch = *in[slot];
        scratch.data<int>()[0] = -1;
      }
    }
    out->emplace_back(at(9) + n + 1);
    out->emplace_back(91 + i);
    for (int step = 0; step <= 3; ++step) {
      int count = step == 3 ? 4 : 1;
      std::vector<int> ids(k * count);
      std::vector<float> weights(k * count);
      for (int row = 0; row < count; ++row) {
        std::iota(ids.begin() + k * row, ids.begin() + k * (row + 1), 0);
        int token = step == 3 ? (row == n ? anchor : row) : step;
        weights[row * k + token] = 1;
      }
      out->emplace_back(ids.begin(), mx::Shape{count, k});
      out->emplace_back(weights.begin(), mx::Shape{count, k});
      out->emplace_back(weights.begin(), mx::Shape{count, k});
    }
    out->emplace_back(mx::array({20, 20, 20, 20}));
    return "";
  }
};

int main() {
  mx::set_default_device(mx::Device::cpu);
  std::vector<int> table(k);
  std::iota(table.begin(), table.end(), 0);
  std::vector<double> draws;
  for (int i = 1; i <= 21; ++i) draws.push_back(i / 64.);
  std::vector<mx::array> values;
  for (int v : {50, 10, 42, 43, 70, 60, -10}) values.emplace_back(v);
  values.emplace_back(draws.begin(), mx::Shape{7}, mx::float32);
  for (int v : {55, 170, 90}) values.emplace_back(v);
  Inputs inputs;
  for (auto& v : values) inputs.push_back(&v);
  for (int bad : {-1, 0, 1, 2}) {
    Loop loop(table, k, {}, {});
    Graph graph;
    Rows device{0, bad};
    auto result = loop.replay(device, graph, inputs, {}, draws, 3, 8, true, 7, 3, {2, 3, 8});
    int committed = bad < 0 ? 3 : bad;
    assert(result.records.size() == size_t(committed));
    assert(result.executed == (bad < 0 ? 3 : bad + 1));
    assert(result.reason == (bad < 0 ? "" : "host_draw_differs"));
    assert(result.stats.launches == 2 * size_t(result.executed));
    if (committed) {
      assert(*result.outputs.at(8).data<int>() == 170 + result.consumed);
      assert(*result.outputs.at(9).data<int>() == 90 + committed);
      assert(result.outputs.at(7).buffer().ptr() == inputs[8]->buffer().ptr());
    } else assert(result.outputs.empty());
  }
  Loop loop(table, k, {12}, {});
  Graph graph;
  Rows device;
  auto stopped = loop.replay(device, graph, inputs, {}, draws, 3, 8, true, 7, 3, {2, 3, 8});
  assert(stopped.records.size() == 2 && stopped.consumed == 3);
  stopped.outputs.clear();  // release the returned bank aliases before the next request
  Loop ev(table, k, {}, {});
  const std::vector<double> policy{10, 0, 0, 1, .12, .90, 10., 2., .35, 1., 1., 1.};
  assert(ev.prepare({}, policy) == 3);
  Rows first;
  auto retry = ev.replay(first, graph, inputs, {}, draws, 3, 8, true, 7, 3, {2, 3, 8}, false);
  assert(retry.reason == "adaptive_width" && retry.records.empty() && retry.outputs.empty());
  assert(ev.prepare({}, policy) == 2);
  assert(ev.prepare({}, policy) == 3);
  graph.clobbered_inputs.push_back(9);
  auto refused = ev.replay(first, graph, inputs, {}, draws, 3, 8, true, 7, 3, {2, 3, 8});
  assert(refused.reason == "unsafe_donation" && first.calls == 1);
  for (int prior : {0, 1}) {
    Graph moved;
    moved.outputs[5].alias_input = moved.outputs[7].alias_input = -1;
    values[2] = mx::array(42);
    values[8] = mx::array(55);
    Loop stop(table, k, {0}, {});
    Rows relocating{.stop_first = prior == 0};
    auto rollback = stop.replay(relocating, moved, inputs, {}, draws, 3, 8, true, 7, 3, {2, 3, 8}, false);
    assert(rollback.reason == "accepted_stop" && rollback.executed == prior + 1);
    assert(rollback.records.size() == size_t(prior) && rollback.consumed == prior);
    assert(*inputs[2]->data<int>() == -1 && *inputs[8]->data<int>() == -1);
    assert(*rollback.outputs.at(5).data<int>() == 42 && *rollback.outputs.at(6).data<int>() == 43);
    assert(*rollback.outputs.at(7).data<int>() == 55);
    if (prior) {
      assert(*rollback.outputs.at(8).data<int>() == 171 && *rollback.outputs.at(9).data<int>() == 91);
    }
  }
  std::puts("CPU replay control passed: recurrent binding, shifted positions, draws, rollback, stop, EV, donation");
}
