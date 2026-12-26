#include "copy_lane.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

namespace mtplx_engine::copying {
namespace {

constexpr uint64_t kBase = 0x9E3779B97F4A7C55ull;
constexpr uint32_t kSpanSpelled = 12;  // marks a key covers when the words are known as text
constexpr uint32_t kSpanPlain = 5;     // and words, when they are not
constexpr size_t kBack = 40;           // words behind a place that are compared
constexpr int kCandidates = 12;        // places compared at most
constexpr size_t kNearBefore = 8;      // where a passage is looked for again after a change
constexpr size_t kNearAfter = 256;
constexpr int kNearMarks = 8;          // marks that are enough there, and words when the words are not known as text
constexpr int kNearWords = 2;
constexpr int kNearAhead = 8;          // marks another place must agree further to be preferred
constexpr double kCredit = 0.25;       // the part of its old length a passage found again starts with
constexpr int kLong = 20;              // words after which the change was one in a passage that is copied on purpose
constexpr size_t kForgotten = 1024;                  // words after which that place says nothing any more
constexpr int kSettled = 12;    // words after which a passage found again counts like any other
constexpr size_t kAhead = 160;  // words looked over for the next line end of a source

uint64_t mix(uint64_t h) {
  h ^= h >> 32;
  h *= 0xD6E8FEB86659FD93ull;
  h ^= h >> 32;
  h *= 0xD6E8FEB86659FD93ull;
  return h ^ (h >> 32);
}

uint64_t hash_bytes(const void* data, size_t size, uint64_t h) {
  const auto* p = static_cast<const uint8_t*>(data);
  h ^= size * kBase;
  for (; size >= 8; p += 8, size -= 8) {
    uint64_t part;
    std::memcpy(&part, p, 8);
    h = (h ^ part) * kBase;
    h ^= h >> 29;
  }
  uint64_t rest = 0;
  std::memcpy(&rest, p, size);
  return mix(h ^ rest);
}

bool digit(uint8_t c) { return c >= '0' && c <= '9'; }

// ---- how a text is cut into pieces

enum class Kind : uint8_t { kLetter, kDigit, kBlank, kLine, kOther };

// The kind of the character at `at`, and its bytes. Beyond ASCII only the common signs are told from letters.
Kind kind_at(std::string_view text, size_t at, size_t& bytes) {
  const uint8_t c = text[at];
  bytes = 1;
  if (c < 0x80) {
    if ((c | 0x20) >= 'a' && (c | 0x20) <= 'z') return Kind::kLetter;
    if (digit(c)) return Kind::kDigit;
    if (c == '\n' || c == '\r') return Kind::kLine;
    return c == ' ' || (c >= 9 && c <= 13) ? Kind::kBlank : Kind::kOther;
  }
  const size_t want = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : 2;
  bytes = std::min(want, text.size() - at);
  if (bytes < want || c < 0xC0) return Kind::kOther;
  uint32_t code = c & (0xFF >> (want + 1));
  for (size_t i = 1; i < want; ++i) code = code << 6 | (uint8_t(text[at + i]) & 0x3F);
  if (code == 0xA0 || code == 0x3000) return Kind::kBlank;
  const bool sign = code < 0xC0 ? code != 0xAA && code != 0xB5 && code != 0xBA : code == 0xD7 || code == 0xF7 ||
      (code >= 0x2000 && code < 0x2C00) || (code >= 0x3001 && code < 0x3040) || (code >= 0xE000 && code < 0xF900) ||
      (code >= 0xFE10 && code < 0xFE70) || (code >= 0xFF00 && code < 0xFF21) || code >= 0x1F000;
  return sign ? Kind::kOther : Kind::kLetter;
}

// ---- blocks every chat with the same beginning shares

class Shelf {
 public:
  Chat find(const Chat& before, std::span<const Word> words, uint64_t name) {
    Chat block = held(name);
    return block && same(*block, before, words) ? block : nullptr;
  }

  Chat share(std::unique_ptr<Block> full) {
    const Chat block(full.release(), [this](const Block* gone) {
      forget(gone->name);
      delete gone;
    });
    const Chat first = held(block->name, block);
    return same(*first, block->before, block->words) ? first : block;
  }

  size_t size() {
    std::lock_guard lock(mutex_);
    return blocks_.size();
  }

 private:
  static bool same(const Block& block, const Chat& before, std::span<const Word> words) {
    return block.before == before && std::equal(words.begin(), words.end(), block.words.begin());
  }

  // The block of this name, or `otherwise`, which then takes its place. The caller lets it go, never this lock: the last
  // one to do so calls forget().
  Chat held(uint64_t name, const Chat& otherwise = nullptr) {
    std::lock_guard lock(mutex_);
    const auto it = blocks_.find(name);
    if (it != blocks_.end())
      if (Chat block = it->second.lock()) return block;
    if (otherwise) blocks_[name] = otherwise;
    return otherwise;
  }

  void forget(uint64_t name) {
    std::lock_guard lock(mutex_);
    const auto it = blocks_.find(name);
    if (it != blocks_.end() && it->second.expired()) blocks_.erase(it);
  }

  std::mutex mutex_;
  std::unordered_map<uint64_t, std::weak_ptr<const Block>> blocks_;
};

// Outlives every chat, also those Python lets go at its very end.
Shelf& shelf() {
  static Shelf* const kept = new Shelf;
  return *kept;
}

uint64_t block_name(const Chat& before, std::span<const Word> words, uint64_t speller) {
  return hash_bytes(words.data(), words.size_bytes(), before ? before->name : mix(speller + 1));
}

// ---- line ends and margins

struct LineEnd {
  size_t after;  // where the next line starts
  int slashes;   // 0 for a real line end, 1 for one inside a string, 2 for one inside a string inside a string
};

// The last line end between two marks.
std::optional<LineEnd> line_end(std::string_view gap) {
  for (size_t i = gap.size(); i-- > 0;) {
    if (gap[i] == '\n' || gap[i] == '\r') return LineEnd{i + 1, 0};
    if ((gap[i] == 'n' || gap[i] == 'r') && i > 0 && gap[i - 1] == '\\') {
      size_t from = i;
      while (from > 0 && gap[from - 1] == '\\') --from;
      return LineEnd{i + 1, int(i - from)};
    }
  }
  return std::nullopt;
}

// A margin as it stands in a file: escaped tabs become tabs, the backslash of what follows goes.
std::string plain_margin(std::string_view text) {
  std::string out;
  for (size_t i = 0; i < text.size(); ++i) {
    if (text[i] != '\\') {
      out.push_back(text[i]);
    } else if (i + 1 < text.size() && text[i + 1] == 't') {
      out.push_back('\t');
      ++i;
    }
  }
  return out;
}

// How much of a margin is a line number with its separator; `spaced` when a blank belongs to the separator.
size_t number_part(std::string_view margin, bool* spaced = nullptr) {
  size_t at = 0;
  while (at < margin.size() && (margin[at] == ' ' || margin[at] == '\t')) ++at;
  const size_t first = at;
  while (at < margin.size() && digit(margin[at])) ++at;
  if (at == first || at == margin.size()) return 0;
  if (spaced) *spaced = (margin[at] == ':' || margin[at] == '|') && at + 1 < margin.size() && margin[at + 1] == ' ';
  if (margin[at] == '\t' || margin[at] == '|' || margin[at] == ':') return at + 1;
  return margin.substr(at).starts_with("\u2192") ? at + 3 : 0;
}

}  // namespace

size_t live_blocks() { return shelf().size(); }

Chat held_chat(std::span<const Word> words, uint64_t speller) {
  Chat last;
  for (; words.size() >= Block::kWords; words = words.subspan(Block::kWords)) {
    const auto part = words.first(Block::kWords);
    Chat next = shelf().find(last, part, block_name(last, part, speller));
    if (!next) break;
    last = std::move(next);
  }
  return last;
}

// ---- Speller

Speller::Speller(const std::vector<std::string>& pieces, std::vector<int32_t> ranks, Cut cut)
    : ranks_(std::move(ranks)), cut_(cut) {
  static std::atomic<uint64_t> made{0};
  name_ = ++made;
  if (!ranks_.empty() && ranks_.size() != pieces.size()) throw std::invalid_argument("one rank a token");
  size_t bytes = 0;
  for (const auto& piece : pieces) bytes += piece.size();
  bytes_.reserve(bytes);
  starts_.reserve(pieces.size() + 1);
  for (const auto& piece : pieces) {
    starts_.push_back(uint32_t(bytes_.size()));
    bytes_ += piece;
  }
  starts_.push_back(uint32_t(bytes_.size()));
  size_t slots = 1024;
  while (slots < 2 * pieces.size()) slots *= 2;
  table_.assign(slots, -1);
  for (Word word = 0; word < Word(pieces.size()); ++word) {
    const auto piece = text(word);
    if (piece.empty() || find(piece) >= 0) continue;
    size_t slot = hash_bytes(piece.data(), piece.size(), 0) & (slots - 1);
    while (table_[slot] >= 0) slot = (slot + 1) & (slots - 1);
    table_[slot] = word;
  }
}

size_t Speller::bytes() const {
  return bytes_.capacity() + 4 * (starts_.capacity() + ranks_.capacity() + table_.capacity());
}

Word Speller::find(std::string_view piece) const {
  const size_t mask = table_.size() - 1;
  for (size_t slot = hash_bytes(piece.data(), piece.size(), 0) & mask; table_[slot] >= 0; slot = (slot + 1) & mask)
    if (text(table_[slot]) == piece) return table_[slot];
  return -1;
}

int32_t Speller::rank(std::string_view piece) const {
  const Word word = find(piece);
  return word < 0 ? INT32_MAX : ranks_.empty() ? word : ranks_[word];
}

size_t Speller::piece_end(std::string_view text, size_t at) const {
  const size_t end = text.size();
  size_t bytes = 0, next = 0, i = at;
  const auto kind = [&](size_t place) { return kind_at(text, place, next); };
  if (!cut_.digits) {  // line ends together, else the blanks in front and everything up to the next one
    if (text[at] == '\n') return std::min(text.find_first_not_of('\n', at), end);
    i = std::min(text.find_first_not_of(' ', at), end);
    return std::min(text.find_first_of(" \n", i), end);
  }
  const Kind first = kind_at(text, at, bytes);
  const auto contraction = [&](size_t place) -> size_t {  // 's 't 'm 'd 're 've 'll
    if (place + 1 >= end || text[place] != '\'') return place;
    const char a = char(text[place + 1] | 0x20), b = place + 2 < end ? char(text[place + 2] | 0x20) : ' ';
    if (a == 's' || a == 't' || a == 'm' || a == 'd') return place + 2;
    return (a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l') ? place + 3 : place;
  };
  if (!cut_.cased && contraction(at) > at) return contraction(at);
  if (first != Kind::kDigit && first != Kind::kLine) {  // letters, with one sign or blank in front
    const size_t letters = i = first == Kind::kLetter ? at : at + bytes;
    const auto capital = [&](size_t place) { return text[place] >= 'A' && text[place] <= 'Z'; };
    while (cut_.cased && i < end && capital(i)) ++i;
    while (i < end && kind(i) == Kind::kLetter && !(cut_.cased && capital(i))) i += next;
    if (i > letters) return i;
  }
  if (first == Kind::kDigit) {
    for (i = at; i < end && digit(text[i]);) ++i;
    const size_t most = size_t(cut_.digits), all = i - at;
    return at + (all <= most ? all : cut_.grouped && all % most ? all % most : most);
  }
  i = text[at] == ' ' ? at + 1 : at;  // signs, with one space in front and the line ends behind
  if (i < end && kind(i) == Kind::kOther) {
    while (i < end && kind(i) == Kind::kOther) i += next;
    while (i < end && (kind(i) == Kind::kLine || (cut_.cased && text[i] == '/'))) i += next;
    return i;
  }
  size_t last_line = 0, last_blank = at;  // blanks up to the last line end, or all but the one before a word
  for (i = at; i < end; i += next) {
    const Kind k = kind(i);
    if (k != Kind::kBlank && k != Kind::kLine) break;
    if (k == Kind::kLine) last_line = i + next;
    last_blank = i;
  }
  if (last_line) return last_line;
  return i < end && last_blank > at ? last_blank : i;
}

void Speller::merge(std::string_view piece, std::vector<Word>& out) const {
  if (const Word whole = find(piece); whole >= 0) {
    out.push_back(whole);
    return;
  }
  constexpr size_t kMost = 256;
  if (piece.size() > kMost) {
    merge(piece.substr(0, kMost), out);
    return merge(piece.substr(kMost), out);
  }
  std::array<uint16_t, kMost + 1> start;
  std::array<int32_t, kMost + 1> joined;  // the rank of a part together with the one behind it
  size_t parts = piece.size();
  for (size_t i = 0; i <= parts; ++i) start[i] = uint16_t(i);
  const auto pair = [&](size_t i) {
    return i + 2 <= parts ? rank(piece.substr(start[i], start[i + 2] - start[i])) : INT32_MAX;
  };
  for (size_t i = 0; i < parts; ++i) joined[i] = pair(i);
  while (parts > 1) {
    const size_t i = size_t(std::min_element(joined.begin(), joined.begin() + parts) - joined.begin());
    if (joined[i] == INT32_MAX) break;
    std::copy(start.begin() + i + 2, start.begin() + parts + 1, start.begin() + i + 1);
    std::copy(joined.begin() + i + 2, joined.begin() + parts, joined.begin() + i + 1);
    --parts;
    joined[i] = pair(i);
    if (i > 0) joined[i - 1] = pair(i - 1);
  }
  for (size_t i = 0; i < parts; ++i) {
    const Word word = find(piece.substr(start[i], start[i + 1] - start[i]));
    if (word < 0) return;  // no token for this byte: the draft ends here
    out.push_back(word);
  }
}

void Speller::spell(std::string_view text, bool cut_off, size_t most, std::vector<Word>& out) const {
  for (size_t at = 0; at < text.size() && out.size() < most;) {
    const size_t end = piece_end(text, at);
    if (end >= text.size() && cut_off) break;
    merge(text.substr(at, end - at), out);
    at = end;
  }
  if (out.size() > most) out.resize(most);
}

// ---- Gist

int Gist::settle(uint8_t* marks) {
  const int count = held_count_;
  std::copy_n(held_, count, marks);
  held_count_ = 0;
  if (count) at_ = At::kBody;
  return count;
}

int Gist::byte(uint8_t c, uint8_t* marks) {
  if (slash_) {
    if (c == '\\') return 0;
    slash_ = false;
    if (c == 'n' || c == 'r') c = '\n';
    if (c == 't') c = '\t';
  } else if (c == '\\') {
    slash_ = true;
    return 0;
  }
  const auto hold = [&](At next) {
    held_[held_count_++] = c;
    at_ = next;
    return 0;
  };
  // Digits in front of a line are its number when a tab, an arrow, a bar or a colon follows.
  if (at_ == At::kNumber && digit(c) && held_count_ < 8) return hold(At::kNumber);
  if (at_ == At::kNumber && c == 0xE2) return hold(At::kArrow1);
  if (at_ == At::kArrow1 && c == 0x86) return hold(At::kArrow2);
  if ((at_ == At::kNumber && (c == '\t' || c == '|' || c == ':')) || (at_ == At::kArrow2 && c == 0x92)) {
    held_count_ = 0;
    at_ = At::kAfterNumber;
    return 0;
  }
  int count = settle(marks);
  if (c == '\n' || c == '\r') {
    at_ = At::kLineStart;
    return count;
  }
  if (c == ' ' || c == '\t') return count;
  if (at_ != At::kBody) {
    if (c == '+' || c == '-' || c == '>') return count;
    if (at_ == At::kLineStart && digit(c)) return hold(At::kNumber), count;
    at_ = At::kBody;
  }
  marks[count++] = c;
  return count;
}

// ---- Odds

// Before an answer has shown its own: between new code and edits, from the replay of real edits.
constexpr double kPrior[Odds::kKinds][Odds::kSteps] = {
    // words held:     1     2     3-4   5-7   8-11  12-19 20-39 40-79 80-159 more
    /* the same  */ {0.15, 0.28, 0.60, 0.72, 0.80, 0.90, 0.93, 0.965, 0.985, 0.993},
    /* again     */ {0.30, 0.38, 0.58, 0.74, 0.80, 0.90, 0.93, 0.965, 0.985, 0.993},
    /* a long one*/ {0.10, 0.60, 0.87, 0.93, 0.95, 0.95, 0.96, 0.970, 0.985, 0.993},
    /* rewritten */ {0.30, 0.40, 0.55, 0.70, 0.84, 0.90, 0.95, 0.980, 0.990, 0.995},
    /* a seam    */ {0.30, 0.30, 0.30, 0.30, 0.30, 0.30, 0.30, 0.300, 0.300, 0.300},
};
constexpr double kTrustStart = -0.7;
constexpr double kTrustStep = 0.20;  // how far one word moves it
constexpr double kOwnStep = 0.08;    // and the part of its own kind and length

constexpr int kTurns = 2;            // breaks behind the same words after which one more is expected there
constexpr double kTurned = 0.2;      // what is left of the chance then
constexpr double kTaught = 0.15;     // and how much such a break still says about the rest
constexpr int kRow = 20;             // a passage that has held for longer is no row of a table: nothing is expected there

Odds::Odds() : trust_(kTrustStart) {}

int Odds::step(int agreed) {
  constexpr int kFrom[] = {2, 3, 5, 8, 12, 20, 40, 80, 160};
  int at = 0;
  while (at < kSteps - 1 && agreed >= kFrom[at]) ++at;
  return at;
}

double Odds::holds(Kind kind, int agreed) const {
  const int at = step(agreed);
  const double prior = kPrior[kind][at];
  return 1 / (1 + (1 - prior) / prior * std::exp(-trust_ - own_[kind][at]));
}

void Odds::saw(Kind kind, int agreed, bool held, double weight) {
  const double surprise = weight * (double(held) - holds(kind, agreed));
  if (kind != kSeam) trust_ = std::clamp(trust_ + kTrustStep * surprise, -3.0, 3.0);
  double& own = own_[kind][step(agreed)];
  own = std::clamp(own + kOwnStep * surprise, -2.0, 2.0);
}

// ---- Price

constexpr double kStartBar = 1.10;     // a copy must promise this much more than an ordinary round to begin
constexpr double kStayBar = 0.95;      // and this much to go on
constexpr double kWayBack = 0.10;      // what the first ordinary round after a copy costs more, until one was timed
constexpr double kUsualSlope = 0.40;   // how much of what a passage promises an ordinary round brings as well
constexpr size_t kOrdinaryWords = 7;   // as many words of the passage are looked at for that
constexpr double kPatience = 16;       // how many times the loss a dear width must have missed before it is timed again

double Price::Timed::get(double otherwise) const {
  if (!count) return otherwise;
  std::array<double, kSamples> sorted = last;
  const int all = std::min(count, kSamples), low = (all - 1) / 3;
  std::nth_element(sorted.begin(), sorted.begin() + low, sorted.begin() + all);
  return sorted[low];
}

// Not a time: none was taken, or the clock jumped.
bool timed(const std::optional<double>& ms) { return ms && std::isfinite(*ms) && *ms > 0; }

// What a round of so many rows usually costs, in ordinary rounds.
double usual(int rows) { return 0.7 + 0.025 * rows; }

Price::Price(std::vector<int> widths, const std::map<int, double>& costs_ms, bool steady)
    : widths_(std::move(widths)), steady_(steady) {
  std::sort(widths_.begin(), widths_.end());
  const auto plain = costs_ms.find(0);
  if (plain == costs_ms.end() || plain->second <= 0) return;
  told_ms_ = plain->second;
  for (const auto& [rows, ms] : costs_ms)
    if (rows > 0 && ms > 0)
      for (int i = 0; i < 2; ++i) costs_[rows].add(ms / told_ms_);
}

// What a copied round costs in ordinary rounds. A width that has not run yet costs what its nearest neighbour does, and as
// much more or less as rows usually make. One slow round alone may be bad luck: a second one confirms it.
double Price::ratio(int rows) const {
  const auto known = costs_.find(rows);
  if (known != costs_.end()) {
    const double low = known->second.get(1);
    return known->second.count > 1 ? low : std::min(low, 3 * usual(rows));
  }
  double best = usual(rows);
  int nearest = INT32_MAX;
  for (const auto& [n, times] : costs_) {
    if (times.count < 2 || std::abs(n - rows) >= nearest) continue;
    nearest = std::abs(n - rows);
    best = times.get(1) * usual(rows) / usual(n);
  }
  return best;
}

// What an ordinary round would bring where `beside` words of a passage are expected to stand.
double Price::ordinary_words(double beside) const {
  if (rounds_ <= 0) return 0;
  constexpr double kWeight = 20;  // rounds beside a passage before the usual slope gives way to this answer's
  const double mean = beside_ / rounds_, words = words_ / rounds_;
  const double spread = beside_squared_ - beside_ * mean, along = beside_words_ - beside_ * words;
  return words + (along + kWeight * kUsualSlope) / (spread + kWeight) * (beside - mean);
}

int Price::choose(std::span<const double> stands, int most_rows) {
  expected_ = 0;
  for (const double chance : stands.first(std::min(stands.size(), kOrdinaryWords))) expected_ += chance;
  if (seen_ < 2) return 0;  // nothing to compare with yet
  const double way_back = way_back_.get(kWayBack);
  double kept = 1, best = ordinary_words(expected_) * (after_copy_ ? kStayBar : kStartBar);
  int choice = 0;
  size_t counted = 0;
  looks_.clear();
  for (const int rows : widths_) {
    if (rows > most_rows || rows < 2) continue;
    const size_t words = size_t(rows) - 1;
    for (; counted < std::min(words, stands.size()); ++counted) kept += stands[counted];
    const double breaks = way_back * (1 - (words <= stands.size() ? stands[words - 1] : 0));
    looks_.push_back({rows, kept, kept / (ratio(rows) + breaks), kept / (usual(rows) + breaks)});
    if (looks_.back().rate > best) best = looks_.back().rate, choice = rows;
  }
  for (const Look& look : looks_) {
    if (steady_ || look.rows == choice || look.hoped <= best || look.rate * 4 <= best) continue;
    const double lost = look.kept / look.rate - look.kept / best;
    Doubt& doubt = doubts_[look.rows];
    if ((doubt.missed += look.hoped / best - 1) < kPatience * doubt.times * lost) continue;
    doubt = {0, 2 * doubt.times};
    seemed_ = ratio(look.rows);
    return look.rows;
  }
  return choice;
}

void Price::copied(int rows, int kept, std::optional<double> ms) {
  const double plain = ordinary_ms_.get(0), alone = ordinary_words(expected_);
  after_copy_ = true;
  expected_ = 0;
  if (!timed(ms) || plain <= 0) return;
  if (!steady_) {
    const double cost = *ms / plain;
    if (cost < 0.7 * seemed_) {  // the prices are those of a busy time
      costs_.clear();
      doubts_.clear();
    }
    costs_[rows].add(cost);
  }
  seemed_ = 0;
  if (alone > 0) saved_ms_ += (kept + 1) / alone * plain - *ms;
}

void Price::ordinary(int words, std::optional<double> ms) {
  const bool after = after_copy_;
  const double beside = expected_;
  after_copy_ = false;
  expected_ = 0;
  if (words <= 0) return;
  ++seen_;
  constexpr double kKeep = 1 - 1 / 40.0;
  rounds_ = rounds_ * kKeep + 1;
  words_ = words_ * kKeep + words;
  beside_ = beside_ * kKeep + beside;
  beside_squared_ = beside_squared_ * kKeep + beside * beside;
  beside_words_ = beside_words_ * kKeep + beside * words;
  if (!timed(ms)) return;
  // The first round after a copy also pays for the way back: the drafter reads the passage, and nothing was begun ahead.
  // Never as much as one more round, so what is longer was something else on this Mac.
  if (!after) return ordinary_ms_.add(*ms);
  if (ordinary_ms_.count && !steady_) way_back_.add(std::clamp(*ms / ordinary_ms_.get(*ms) - 1, 0.0, 1.0));
}

std::map<int, double> Price::costs_ms() const {
  std::map<int, double> out;
  const double plain = ordinary_ms_.get(told_ms_);
  if (plain <= 0) return out;
  out[0] = plain;
  for (const auto& [rows, times] : costs_)
    if (times.count > 1) out[rows] = times.get(1) * plain;
  return out;
}

// ---- Lane: the text

Lane::Lane(std::vector<int> widths, const std::map<int, double>& costs_ms, std::shared_ptr<const Speller> speller,
           Word control, bool steady)
    : speller_(std::move(speller)),
      control_(control),
      span_(speller_ ? kSpanSpelled : kSpanPlain),
      drop_(1),
      price_(widths, costs_ms, steady),
      widths_(std::move(widths)) {
  if (widths_.empty()) throw std::invalid_argument("a copy lane needs at least one width");
  for (uint32_t i = 0; i < span_; ++i) drop_ *= kBase;
  std::sort(widths_.begin(), widths_.end());
  start_tail();
}

bool Lane::is_control(Word word) const {
  return word >= control_ || word < 0 || (speller_ && speller_->text(word).empty());
}

// Reads one word on and gives the key of the text up to it, when the word added to its marks.
std::optional<uint64_t> Lane::file(Word word, Reading& reading) const {
  if (is_control(word)) {
    reading = Reading{};
    return std::nullopt;
  }
  const uint32_t before = reading.run;
  const auto mark = [&](uint32_t value) {
    uint32_t& place = reading.ring[reading.slot];
    if (++reading.slot == span_) reading.slot = 0;
    reading.hash = reading.hash * kBase + value + 1;
    if (reading.run >= span_) reading.hash -= (uint64_t(place) + 1) * drop_;
    place = value;
    ++reading.run;
  };
  if (speller_) {
    uint8_t marks[Gist::kMost];
    for (const char c : speller_->text(word))
      for (int i = 0, count = reading.gist.byte(uint8_t(c), marks); i < count; ++i) mark(marks[i]);
  } else {
    mark(uint32_t(word));
  }
  if (reading.run == before || reading.run < span_) return std::nullopt;
  return mix(reading.hash);
}

void Lane::start_tail() {
  tail_ = std::make_unique<Block>();
  tail_->before = shared_;
}

void Lane::adopt(std::shared_ptr<const Block> block) {
  whole_.push_back(block.get());
  shared_ = std::move(block);
  start_tail();
}

void Lane::append(Word word) {
  Block& block = *tail_;
  const int at = block.size++;
  block.words[at] = word;
  if (const auto key = file(word, reading_)) {
    uint16_t& newest = block.newest[*key % Block::kHeads];
    block.older[at] = newest;
    newest = uint16_t(at + 1) | uint16_t(*key >> 60 << 12);
  }
  if (block.size < Block::kWords) return;
  block.after = reading_;
  block.name = block_name(shared_, block.words, speller_ ? speller_->name() : 0);
  adopt(shelf().share(std::move(tail_)));
}

void Lane::read(std::span<const Word> chat) {
  size_t same = 0;
  const size_t held = std::min(size(), chat.size());
  for (size_t n = 0; n <= whole_.size() && same == n * Block::kWords; ++n) {
    const Block& block = n < whole_.size() ? *whole_[n] : *tail_;
    const size_t here = std::min(held - same, size_t(block.size));
    same += size_t(std::mismatch(chat.begin() + same, chat.begin() + same + here, block.words.begin()).first -
                   (chat.begin() + same));
  }
  rewind(size() - same);
  while (same < chat.size()) {
    const auto rest = chat.subspan(same);
    if (tail_->size == 0 && rest.size() >= Block::kWords) {
      const auto words = rest.first(Block::kWords);
      if (Chat block = shelf().find(shared_, words, block_name(shared_, words, speller_ ? speller_->name() : 0))) {
        reading_ = block->after;
        adopt(std::move(block));
        same += Block::kWords;
        continue;
      }
    }
    append(rest.front());
    ++same;
  }
  answer_from_ = size();
}

void Lane::rewind(size_t words) {
  if (!words) return;
  if (words > size()) throw std::invalid_argument("more words taken back than there are");
  const size_t stay = size() - words, blocks = stay / Block::kWords;
  const Block& last = blocks < whole_.size() ? *whole_[blocks] : *tail_;
  const std::vector<Word> part(last.words.begin(), last.words.begin() + stay % Block::kWords);
  while (whole_.size() > blocks) {
    whole_.pop_back();
    shared_ = shared_->before;
  }
  start_tail();
  reading_ = shared_ ? shared_->after : Reading{};
  for (const Word word : part) append(word);
  answer_from_ = std::min(answer_from_, size());
  on_ = quoted_ = quote_slash_ = false;
  lost_agreed_ = -1;
  forecast_.clear();
}

// ---- Lane: where the passage stands

void Lane::trail(size_t end, Trail& out) const {
  out.marks.clear();
  out.places.clear();
  size_t from = end > kBack ? end - kBack : 0;
  for (size_t at = end; at-- > from;)
    if (is_control(word(at))) from = at + 1;
  Gist gist;
  uint8_t marks[Gist::kMost];
  for (size_t at = from; at < end; ++at) {
    if (!speller_) {
      out.marks.push_back(uint32_t(word(at)));
      out.places.push_back({at, 0});
      continue;
    }
    const auto text = speller_->text(word(at));
    for (uint32_t byte = 0; byte < text.size(); ++byte)
      for (int i = 0, count = gist.byte(uint8_t(text[byte]), marks); i < count; ++i) {
        out.marks.push_back(marks[i]);
        out.places.push_back({at, byte});
      }
  }
}

// The places whose last marks have this key, the newest first, until `seen` has had enough.
template <class Seen>
void Lane::candidates(uint64_t key, Seen&& seen) const {
  const size_t bucket = key % Block::kHeads;
  for (const Block* block : whole_) __builtin_prefetch(&block->newest[bucket]);
  for (size_t n = whole_.size() + 1; n-- > 0;) {
    const Block& block = n < whole_.size() ? *whole_[n] : *tail_;
    for (uint16_t link = block.newest[bucket]; link;) {
      const int at = (link & 0xFFF) - 1;
      if (link >> 12 == key >> 60 && !seen(n * Block::kWords + at)) return;
      link = block.older[at];
    }
  }
}

void Lane::find() {
  if (!reading_.run) return;
  trail(size(), own_trail_);
  const auto& own = own_trail_.marks;
  if (own.empty()) return;
  const size_t last = own_trail_.places.back().at;
  size_t best = 0;
  int best_marks = 0;
  const auto agree = [&](size_t at) {
    trail(at + 1, source_trail_);
    const auto& marks = source_trail_.marks;
    return int(std::mismatch(own.rbegin(), own.rend(), marks.rbegin(), marks.rend()).first - own.rbegin());
  };
  // After a small change the source goes on close to where the answer left it.
  bool again = false;
  if (lost_agreed_ >= 0 && size() - lost_when_ < kForgotten) {
    const int enough = speller_ ? kNearMarks : kNearWords;
    const Word word_here = word(last);
    size_t nearest = SIZE_MAX;
    for (size_t at = lost_at_ > kNearBefore ? lost_at_ - kNearBefore : 0, to = std::min(lost_at_ + kNearAfter, last);
         at < to; ++at) {
      if (word(at) != word_here) continue;
      const int marks = agree(at);
      const size_t away = at > lost_at_ ? at - lost_at_ : lost_at_ - at;
      if (marks < enough || marks < best_marks || (marks == best_marks && away >= nearest)) continue;
      best = at, best_marks = marks, nearest = away, again = true;
    }
  }
  if (reading_.run >= span_) {
    int looked = 0;
    candidates(mix(reading_.hash), [&](size_t at) {
      if (at >= last) return true;
      const int marks = agree(at);
      if (marks >= int(span_) && marks > best_marks + (again ? kNearAhead : 0)) best = at, best_marks = marks, again = false;
      return ++looked < kCandidates;
    });
  }
  if (best_marks) {
    take(best + 1, best_marks);
    if (on_ && again) {
      since_again_ = agreed_;
      again_long_ = lost_agreed_ >= kLong;
      agreed_ += int(kCredit * lost_agreed_);
      ++counts_.found_again;
    }
  }
}

// Goes back to where both begin to agree and follows the answer from there, which also shows how it writes the source.
void Lane::take(size_t source_end, int marks) {
  trail(source_end, source_trail_);
  const Place own = own_trail_.places[own_trail_.places.size() - marks];
  const Place source = source_trail_.places[source_trail_.places.size() - marks];
  on_ = true;
  own_from_ = own.at;
  agreed_ = 0;
  since_again_ = -1;
  writing_ = Writing{};
  own_ = source_ = Reader{};
  source_.next = source;
  for (size_t at = own.at; on_ && at < size(); ++at) on_ = follow(at, at == own.at ? own.byte : 0);
}

std::optional<uint32_t> Lane::next_mark(Reader& reader, size_t end) const {
  if (reader.ready_from < reader.ready_count) return reader.ready[reader.ready_from++];
  for (; reader.next.at < end; reader.next = {reader.next.at + 1, 0}) {
    const Word here = word(reader.next.at);
    if (is_control(here)) break;
    if (!speller_) {
      reader.at = reader.next.at++;
      return uint32_t(here);
    }
    const auto text = speller_->text(here);
    while (reader.next.byte < text.size()) {
      const char c = text[reader.next.byte++];
      reader.gap.push_back(c);
      reader.ready_count = uint8_t(reader.gist.byte(uint8_t(c), reader.ready.data()));
      if (!reader.ready_count) continue;
      reader.ready_from = 1;
      reader.at = reader.next.at;
      return reader.ready[0];
    }
  }
  return std::nullopt;
}

// Whether the answer's word at `at` goes the passage's way.
bool Lane::follow(size_t at, uint32_t from) {
  const Word here = word(at);
  if (is_control(here)) return false;
  if (!speller_) {
    if (next_mark(source_, at) != uint32_t(here)) return false;
    own_.at = at;
    ++agreed_;
    return true;
  }
  uint8_t marks[Gist::kMost];
  const auto text = speller_->text(here);
  for (uint32_t byte = from; byte < text.size(); ++byte) {
    own_.gap.push_back(text[byte]);
    const int count = own_.gist.byte(uint8_t(text[byte]), marks);
    for (int i = 0; i < count; ++i) {
      if (next_mark(source_, at) != uint32_t(marks[i])) return false;
      if (i) continue;
      source_.gap.resize(source_.gap.size() - std::min<size_t>(source_.gap.size(), source_.ready_count));
      own_.gap.resize(own_.gap.size() - std::min<size_t>(own_.gap.size(), count));
      learn(source_.gap, own_.gap);
    }
    if (!count) continue;
    own_.at = at;
    own_.gap.clear();
    source_.gap.clear();
  }
  ++agreed_;
  if (since_again_ >= 0) ++since_again_;
  return true;
}

// Both have just ended a line: how the answer writes line ends, and what it does with the margin.
void Lane::learn(const std::string& source_gap, const std::string& own_gap) {
  const auto source = line_end(source_gap), own = line_end(own_gap);
  if (!source || !own) return;
  writing_ = Writing{};
  writing_.learnt = true;
  writing_.to_json = own->slashes > source->slashes;
  writing_.from_json = own->slashes < source->slashes;
  const std::string theirs = plain_margin(std::string_view(source_gap).substr(source->after));
  const std::string ours = plain_margin(std::string_view(own_gap).substr(own->after));
  if (theirs == ours) return;
  const size_t number = number_part(theirs);
  writing_.drop_number = number && !number_part(ours);
  const std::string_view margin = std::string_view(theirs).substr(writing_.drop_number ? number : 0);
  size_t same = 0;
  while (same < std::min(margin.size(), ours.size()) && margin[margin.size() - 1 - same] == ours[ours.size() - 1 - same])
    ++same;
  writing_.cut = margin.size() - same;
  writing_.add = ours.substr(0, ours.size() - same);
}

void Lane::lose() {
  // A passage that broke right after it was found again was the wrong place: half its credit goes.
  lost_agreed_ = since_again_ >= 0 && since_again_ < 4 ? agreed_ / 2 : agreed_;
  lost_at_ = source_.at;
  lost_when_ = size();
  on_ = false;
}

// ---- Lane: how the answer would go on

// Follows what the answer writes: is it inside a string that a tool call opened?
void Lane::quotes(std::string_view text) {
  for (const char c : text) {
    if (c == '\n') {
      quoted_ = quote_slash_ = false;
      before_quote_ = 0;
    } else if (quote_slash_) {
      quote_slash_ = false;
    } else if (c == '\\') {
      quote_slash_ = quoted_;
    } else if (c == '"') {
      const uint8_t b = before_quote_;
      quoted_ = !quoted_ && (b == ':' || b == '[' || b == ',' || b == '{');
      if (quoted_) quoted_at_ = size();
      before_quote_ = c;
    } else if (c != ' ') {
      before_quote_ = uint8_t(c);
    }
  }
}

// The words since the last mark are the same on both sides, so the source's next words can be taken as they are.
bool Lane::raw_place(size_t& at) const {
  const size_t count = size() - own_.at;
  for (size_t i = 0; i < count; ++i)
    if (word(source_.at + i) != word(own_.at + i)) return false;
  at = source_.at + count;
  return true;
}

// Before both have ended a line together: what the source's next line and the answer's open string suggest.
Lane::Writing Lane::guess() const {
  std::string ahead;
  size_t line = std::string::npos;
  for (size_t at = source_.next.at, end = std::min(at + kAhead, size()); at < end && !is_control(word(at)); ++at) {
    ahead += speller_->text(word(at)).substr(at == source_.next.at ? source_.next.byte : 0);
    if (line == std::string::npos) line = ahead.find('\n');
    if (line != std::string::npos && ahead.size() > line + 24) break;
  }
  Writing guess;
  if (line != std::string::npos) {
    guess.to_json = quoted_ && quoted_at_ < own_from_;
    bool spaced = false;
    guess.drop_number = number_part(std::string_view(ahead).substr(line + 1), &spaced) > 0;
    guess.cut = guess.drop_number && spaced;
  } else if (!quoted_) {
    const size_t first = ahead.find("\\n");
    guess.from_json = first != std::string::npos && ahead.find("\\n", first + 2) != std::string::npos;
  }
  return guess;
}

// The source from its last mark on, written the way the answer writes. False: the passage ends before `most` bytes.
bool Lane::render(const Writing& writing, size_t most, std::string& out) const {
  const auto put = [&](char c) {
    const char* const escaped = !writing.to_json ? nullptr
        : c == '\n'                              ? "\\n"
        : c == '\t'                              ? "\\t"
        : c == '\r'                              ? "\\r"
        : c == '"'                               ? "\\\""
        : c == '\\'                              ? "\\\\"
                                                 : nullptr;
    escaped ? void(out += escaped) : out.push_back(c);
  };
  bool slash = false, in_margin = false;
  std::string line;  // a new line until its first mark
  Gist gist;
  uint8_t marks[Gist::kMost];
  const auto begin_line = [&](size_t margin) {
    std::string_view rest = std::string_view(line).substr(0, margin);
    if (writing.drop_number) rest.remove_prefix(number_part(rest));
    rest.remove_prefix(std::min(writing.cut, rest.size()));
    std::string_view add = writing.add;
    while (margin == line.size() && rest.empty() && !add.empty() && add.back() == ' ') add.remove_suffix(1);
    for (const char c : add) put(c);
    for (const char c : rest) put(c);
    for (const char c : std::string_view(line).substr(margin)) put(c);
  };
  for (size_t at = source_.next.at; at < size(); ++at) {
    if (is_control(word(at))) return false;
    for (char c : speller_->text(word(at)).substr(at == source_.next.at ? source_.next.byte : 0)) {
      if (writing.from_json) {
        if (!slash && c == '"') return false;  // the string ends
        if (!slash && c == '\\') {
          slash = true;
          continue;
        }
        if (slash) c = c == 'n' ? '\n' : c == 't' ? '\t' : c == 'r' ? '\r' : c;
        slash = false;
      }
      if (c == '\n') {
        if (in_margin) begin_line(line.size() - size_t(gist.byte('\n', marks)));
        put('\n');
        gist = Gist{};
        gist.byte('\n', marks);
        line.clear();
        in_margin = true;
      } else if (in_margin) {
        line.push_back(c);
        if (const int count = gist.byte(c == '\\' ? 'x' : uint8_t(c), marks)) {
          begin_line(line.size() - size_t(count));
          in_margin = false;
        }
      } else {
        put(c);
      }
    }
    if (out.size() >= most) return true;
  }
  return false;
}

// What the answer writes next if it goes on with the passage.
void Lane::forecast(size_t most) {
  forecast_.clear();
  forecast_next_ = 0;
  rewritten_ = false;
  const Writing writing = !speller_ || writing_.learnt ? writing_ : guess();
  if (writing.same() && raw_place(forecast_at_)) {
    while (forecast_.size() < most) {
      // A passage that runs into the end of the answer goes on with what it has just given.
      const size_t at = forecast_at_ + forecast_.size();
      const Word next = at < size() ? word(at) : forecast_[at - size()];
      if (is_control(next)) return;
      forecast_.push_back(next);
    }
    return;
  }
  if (!speller_) return;
  rewritten_ = true;
  forecast_at_ = source_.next.at;
  std::string text;
  const bool cut_off = render(writing, 6 * most + 64, text);
  if (!text.starts_with(own_.gap)) return;
  // The answer's last word is spelled with it: a text that would have been cut otherwise there does not go on like this.
  const Word last = word(size() - 1);
  text.replace(0, own_.gap.size(), speller_->text(last));
  speller_->spell(text, cut_off, most + 1, forecast_);
  const bool goes_on = !forecast_.empty() && forecast_.front() == last;
  goes_on ? void(forecast_.erase(forecast_.begin())) : forecast_.clear();
}

// Which odds the word `ahead` places on has. A passage found again after a small change starts with its own. One that
// comes to where its own copy began ends there, unless the text goes round in a circle.
std::pair<Odds::Kind, int> Lane::standing(size_t ahead) const {
  if (ahead > 0 && forecast_at_ + ahead == own_from_) return {Odds::kSeam, 1};
  if (rewritten_) return {Odds::kRewritten, forecast_agreed_ + int(ahead)};
  const int again = forecast_again_ < 0 ? kSettled : forecast_again_ + int(ahead);
  if (again < kSettled) return {forecast_again_long_ ? Odds::kLongFoundAgain : Odds::kFoundAgain, again};
  return {Odds::kSame, forecast_agreed_ + int(ahead)};
}

// The slot in turns_ of the words in front of the expected word `ahead` places on.
size_t Lane::turn(size_t ahead, size_t words) const {
  uint64_t key = words;
  for (size_t back = std::min(words, size() + ahead); back > 0; --back)
    key = (key + uint32_t(back <= ahead ? forecast_[ahead - back] : word(size() + ahead - back))) * 0x9E3779B97F4A7C15ull;
  return key >> 54;
}

bool Lane::turns(size_t ahead, int agreed) const {
  return agreed < kRow && (turns_[turn(ahead, 1)] >= kTurns || turns_[turn(ahead, 3)] >= kTurns);
}

// ---- Lane: the calls of a round

std::optional<Draft> Lane::propose(int most_rows) {
  forecast_.clear();
  forecast_next_ = 0;
  if (size() == dud_at_) return std::nullopt;
  if (!on_) find();
  if (!on_) return std::nullopt;
  int widest = 8;
  for (const int rows : widths_)
    if (rows <= most_rows) widest = std::max(widest, rows);
  forecast(size_t(widest) - 1);
  if (forecast_.empty()) return std::nullopt;
  forecast_agreed_ = agreed_;
  forecast_again_ = since_again_;
  forecast_again_long_ = again_long_;
  ++counts_.offers;
  stands_.clear();
  double chance = 1;
  for (size_t i = 0; i < forecast_.size(); ++i) {
    const auto [kind, agreed] = standing(i);
    stands_.push_back(chance *= odds_.holds(kind, agreed) * (turns(i, agreed) ? kTurned : 1));
  }
  const int rows = price_.choose(stands_, most_rows);
  if (!rows) return std::nullopt;
  Draft draft;
  draft.words.assign(forecast_.begin(), forecast_.begin() + std::min(forecast_.size(), size_t(rows) - 1));
  draft.left = forecast_.size();
  draft.words.resize(size_t(rows) - 1, draft.words.back());
  draft.at = forecast_at_;
  draft.own = forecast_at_ >= answer_from_;
  offered_at_ = size();
  return draft;
}

void Lane::wrote(std::span<const Word> words) {
  for (const Word next : words) {
    if (forecast_next_ < forecast_.size()) {
      const bool held = forecast_[forecast_next_] == next;
      const auto [kind, agreed] = standing(forecast_next_);
      odds_.saw(kind, agreed, held, !held && turns(0, agreed) ? kTaught : 1);
      for (const size_t before : {1, 3}) {
        int8_t& breaks = turns_[turn(0, before)];
        breaks = held ? std::max(breaks - 1, 0) : std::min(breaks + 1, kTurns + 1);
      }
      held ? void(++forecast_next_) : forecast_.clear();
    }
    if (speller_) quotes(speller_->text(next));
    append(next);
    if (on_ && !follow(size() - 1, 0)) lose();
  }
}

void Lane::result(int rows, int kept, std::optional<double> ms) {
  const bool own = forecast_at_ >= answer_from_;
  ++counts_.rounds;
  counts_.drafted += rows - 1;
  counts_.kept += kept;
  if (!kept) dud_at_ = offered_at_;
  counts_.own_rounds += own;
  counts_.own_kept += own ? kept : 0;
  counts_.rewritten_rounds += rewritten_;
  auto& [rounds, words] = counts_.by_rows[rows];
  ++rounds;
  words += kept;
  price_.copied(rows, kept, ms);
}

void Lane::ordinary(int words, std::optional<double> ms) { price_.ordinary(words, ms); }

}  // namespace mtplx_engine::copying
