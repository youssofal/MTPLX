// mtplx._engine.CopyLane, CopySpeller, CopyDraft and CopyChat (engine/copy_lane.h).

#include "../engine/copy_lane.h"

#include <algorithm>
#include <array>
#include <cstring>

#include <nanobind/nanobind.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/vector.h>

#include "mlx/array.h"

namespace nb = nanobind;
namespace mx = mlx::core;
using namespace nb::literals;
using namespace mtplx_engine::copying;

namespace {

Word word_of(int64_t value) {
  if (value != Word(value)) throw nb::value_error("a token id does not fit 32 bits");
  return Word(value);
}

// A list or tuple of ids, or an array('q') or int64 numpy array of them, which costs no Python object a word.
std::vector<Word> words_of(nb::handle given) {
  if (PyObject_CheckBuffer(given.ptr())) {
    Py_buffer view;
    if (PyObject_GetBuffer(given.ptr(), &view, PyBUF_CONTIG_RO | PyBUF_FORMAT)) throw nb::python_error();
    const bool wide = view.itemsize == 8 && view.format && std::strchr("ql", view.format[0]);
    std::vector<Word> words;
    try {
      if (!wide) throw nb::type_error("token ids come as a list, a tuple or 64-bit integers");
      const auto* values = static_cast<const int64_t*>(view.buf);
      words.resize(size_t(view.len / 8));
      std::transform(values, values + words.size(), words.begin(), word_of);
    } catch (...) {
      PyBuffer_Release(&view);
      throw;
    }
    PyBuffer_Release(&view);
    return words;
  }
  const nb::object items = nb::steal(PySequence_Fast(given.ptr(), "a sequence of token ids is needed"));
  if (!items.is_valid()) throw nb::python_error();
  PyObject* const* item = PySequence_Fast_ITEMS(items.ptr());
  std::vector<Word> words(size_t(PySequence_Fast_GET_SIZE(items.ptr())));
  for (Word& word : words) {
    const long value = PyLong_AsLong(*item++);
    if (value == -1 && PyErr_Occurred()) throw nb::python_error();
    word = word_of(value);
  }
  return words;
}

std::shared_ptr<Speller> speller_of(nb::handle pieces, std::optional<std::vector<int32_t>> ranks, int digits, bool grouped,
                                    bool cased) {
  std::vector<std::string> text;
  text.reserve(nb::len(pieces));
  for (nb::handle piece : pieces) {
    if (piece.is_none()) {
      text.emplace_back();
    } else {
      const auto bytes = nb::cast<nb::bytes>(piece);
      text.emplace_back(static_cast<const char*>(bytes.data()), bytes.size());
    }
  }
  return std::make_shared<Speller>(text, ranks ? std::move(*ranks) : std::vector<int32_t>{}, Cut{digits, grouped, cased});
}

// The bytes of a piece in which every byte is written as the character GPT-2 gave it. None for an added token.
std::string byte_level(std::string_view piece) {
  static const auto byte_of = [] {
    std::array<int, 512> table;
    table.fill(-1);
    for (int byte = 0, next = 256; byte < 256; ++byte) {
      const bool shown = (byte >= 0x21 && byte <= 0x7E) || (byte >= 0xA1 && byte <= 0xAC) || byte >= 0xAE;
      table[size_t(shown ? byte : next++)] = byte;
    }
    return table;
  }();
  std::string bytes;
  for (size_t i = 0; i < piece.size();) {
    const auto c = uint8_t(piece[i]);
    if (c >= 0xE0 || (c >= 0x80 && i + 1 >= piece.size())) return {};
    const size_t code = c < 0x80 ? c : size_t(c & 0x1F) << 6 | (uint8_t(piece[i + 1]) & 0x3F);
    i += c < 0x80 ? 1 : 2;
    if (code >= byte_of.size() || byte_of[code] < 0) return {};
    bytes.push_back(char(byte_of[code]));
  }
  return bytes;
}

// The bytes of a piece that is plain text with one sign for a blank, or one byte as <0x0A>.
std::string marked_blanks(std::string_view piece) {
  if (piece.size() == 6 && piece.starts_with("<0x") && piece.back() == '>')
    return std::string(1, char(std::stoi(std::string(piece.substr(3, 2)), nullptr, 16)));
  constexpr std::string_view kBlank = "\u2581";
  std::string text;
  for (size_t i = 0; i < piece.size();) {
    const bool blank = piece.substr(i).starts_with(kBlank);
    text.push_back(blank ? ' ' : piece[i]);
    i += blank ? kBlank.size() : 1;
  }
  return text;
}

// The speller of a tokenizer's own vocabulary, {piece: id}.
std::shared_ptr<Speller> speller_from(nb::dict vocabulary, bool bytes, int digits, bool grouped, bool cased) {
  std::vector<std::string> pieces;
  for (const auto [piece, id] : vocabulary) {
    const size_t at = size_t(word_of(nb::cast<int64_t>(id)));
    if (at >= pieces.size()) pieces.resize(at + 1);
    Py_ssize_t size = 0;
    const char* text = PyUnicode_AsUTF8AndSize(piece.ptr(), &size);
    if (!text) throw nb::python_error();
    pieces[at] = bytes ? byte_level({text, size_t(size)}) : marked_blanks({text, size_t(size)});
  }
  return std::make_shared<Speller>(pieces, std::vector<int32_t>{}, Cut{digits, grouped, cased});
}

struct PyDraft {
  Draft draft;
  Word control;
};

struct PyChat {
  Chat last;
  size_t words() const {
    size_t blocks = 0;
    for (const Block* block = last.get(); block; block = block->before.get()) ++blocks;
    return blocks * Block::kWords;
  }
};

struct PyLane {
  Lane lane;
  Word control;
};

}  // namespace

void bind_copy_lane(nb::module_& m) {
  nb::class_<Speller>(m, "CopySpeller")
      // One piece an id, None for a control token. How it cuts: struct Cut.
      .def(nb::new_(&speller_of), "pieces"_a, "ranks"_a = nb::none(), "digits"_a = 1, "grouped"_a = false, "cased"_a = false)
      // From {piece: id}. byte_level: written the GPT-2 way, else as text with a sign for the blank.
      .def_static("of", &speller_from, "vocabulary"_a, "byte_level"_a = true, "digits"_a = 1, "grouped"_a = false, "cased"_a = false)
      .def("spell",
           [](const Speller& speller, nb::bytes text) {
             std::vector<Word> words;
             speller.spell({static_cast<const char*>(text.data()), text.size()}, false, SIZE_MAX, words);
             return words;
           })
      .def("text", [](const Speller& speller, Word word) {
        const auto text = speller.text(word);
        return nb::bytes(text.data(), text.size());
      }, "token"_a)
      .def_prop_ro("nbytes", &Speller::bytes);

  nb::class_<PyDraft>(m, "CopyDraft")
      // Any words as a draft: a rehearsal proves the copied rounds before an answer needs them.
      .def("__init__", [](PyDraft* self, nb::handle tokens, Word control) {
        new (self) PyDraft{Draft{words_of(tokens)}, control};
      }, "tokens"_a, "control"_a)
      .def_prop_ro("tokens", [](const PyDraft& d) { return d.draft.words; })
      .def_prop_ro("rows", [](const PyDraft& d) { return d.draft.words.size() + 1; })
      .def_prop_ro("at", [](const PyDraft& d) { return d.draft.at; })
      .def_prop_ro("own", [](const PyDraft& d) { return d.draft.own; })
      .def_prop_ro("left", [](const PyDraft& d) { return d.draft.left; })
      .def("__len__", [](const PyDraft& d) { return d.draft.words.size(); })
      .def("ids", [](const PyDraft& d, Word last_word) {
        std::vector<int32_t> rows{last_word};
        rows.insert(rows.end(), d.draft.words.begin(), d.draft.words.end());
        return mx::array(rows.data(), {1, int(rows.size())}, mx::int32);
      }, "last_word"_a)
      // What a sampled check reads of a drafter: all of its mass on the copied word, none on the others it names.
      .def("mass", [](const PyDraft& d, int support) {
        if (support < 1 || support > d.control) throw nb::value_error("support out of range");
        const int rows = int(d.draft.words.size());
        std::vector<int32_t> ids(size_t(rows) * support);
        std::vector<float> mass(ids.size(), 0.0f);
        for (int row = 0; row < rows; ++row) {
          mass[size_t(row) * support] = 1.0f;
          for (int i = 0; i < support; ++i)
            ids[size_t(row) * support + i] = int32_t((int64_t(d.draft.words[row]) + i) % d.control);
        }
        return nb::make_tuple(mx::array(ids.data(), {rows, support}, mx::int32),
                              mx::array(mass.data(), {rows, support}, mx::float32));
      }, "support"_a);

  m.def("copy_blocks", &live_blocks);  // full blocks that some chat still holds
  nb::class_<PyChat>(m, "CopyChat").def("__len__", &PyChat::words);
  // What of these words a living lane or a saved chat has filed. Files nothing itself; None when there is nothing.
  m.def("copy_chat", [](nb::handle tokens, const Speller* speller) -> std::optional<PyChat> {
    Chat last = held_chat(words_of(tokens), speller ? speller->name() : 0);
    if (!last) return std::nullopt;
    return PyChat{std::move(last)};
  }, "tokens"_a, "speller"_a.none() = nb::none());

  nb::class_<PyLane>(m, "CopyLane")
      .def("__init__", [](PyLane* self, std::vector<int> widths, std::optional<std::map<int, double>> costs_ms,
                          std::shared_ptr<Speller> speller, std::optional<Word> control, bool steady) {
        const Word last = control.value_or(INT32_MAX);
        new (self) PyLane{Lane(std::move(widths), costs_ms.value_or(std::map<int, double>{}), std::move(speller), last, steady), last};
      }, "widths"_a, "costs_ms"_a = nb::none(), "speller"_a = nb::none(), "control"_a = nb::none(), "steady"_a = false)
      .def("read", [](PyLane& self, nb::handle tokens) { self.lane.read(words_of(tokens)); }, "tokens"_a)
      .def("wrote", [](PyLane& self, nb::handle tokens) { self.lane.wrote(words_of(tokens)); }, "tokens"_a)
      .def("propose", [](PyLane& self, int max_rows) -> std::optional<PyDraft> {
        auto draft = self.lane.propose(max_rows);
        if (!draft) return std::nullopt;
        return PyDraft{std::move(*draft), self.control};
      }, "max_rows"_a)
      .def("result", [](PyLane& self, int rows, int kept, std::optional<double> ms) { self.lane.result(rows, kept, ms); }, "rows"_a, "kept"_a, "ms"_a = nb::none())
      .def("ordinary", [](PyLane& self, int tokens, std::optional<double> ms) { self.lane.ordinary(tokens, ms); }, "tokens"_a, "ms"_a = nb::none())
      .def("rewind", [](PyLane& self, size_t words) { self.lane.rewind(words); }, "words"_a)
      .def("chat", [](const PyLane& self) { return PyChat{self.lane.chat()}; })
      .def("__len__", [](const PyLane& self) { return self.lane.size(); })
      // For tests: where the passage at hand stands and how many words agree; what is expected next.
      .def_prop_ro("passage", [](const PyLane& self) { return self.lane.passage(); })
      .def("forecast", [](const PyLane& self) { return self.lane.expected(); })
      .def_prop_ro("standing", [](const PyLane& self) { return self.lane.standing(); })
      .def("stats", [](const PyLane& self) {
        const auto& counts = self.lane.counts();
        nb::dict out, by_rows;
        out["rounds"] = counts.rounds;
        out["offers"] = counts.offers;
        out["drafted"] = counts.drafted;
        out["kept"] = counts.kept;
        out["own_rounds"] = counts.own_rounds;
        out["own_kept"] = counts.own_kept;
        out["rewritten_rounds"] = counts.rewritten_rounds;
        out["found_again"] = counts.found_again;
        for (const auto& [rows, seen] : counts.by_rows) by_rows[nb::cast(rows)] = nb::make_tuple(seen.first, seen.second);
        out["by_rows"] = by_rows;
        out["ms_saved"] = self.lane.price().saved_ms();
        out["costs_ms"] = self.lane.price().costs_ms();
        out["index_bytes"] = (self.lane.size() / Block::kWords + 1) * sizeof(Block);
        return out;
      });
}
