// Copied text.
//
// An answer often repeats what its chat already holds: a file with one line changed, a quoted error, code it wrote a
// moment ago. What followed the passage last time is then a free draft. The lane finds the passage, spells out how the
// answer would go on with it, and says whether checking that is a better bet than an ordinary round.
//
// A guess costs time and never a word: the model's own check decides what stays. Nothing here touches the GPU, and no
// word it sees is ever logged.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace mtplx_engine::copying {

using Word = int32_t;

// How a tokenizer cuts a text into pieces before it merges bytes.
struct Cut {
  int digits = 1;        // of a number in one piece; 0: pieces end only at blanks and line ends
  bool grouped = false;  // counted from the number's end: 12 345
  bool cased = false;    // "fooBar" is cut in front of the B
};

// What each token of a vocabulary writes, and how a text is cut into tokens: pieces, then the lowest rank merges first.
// Where a tokenizer does it otherwise, the draft is refused and nothing else happens.
class Speller {
 public:
  // An empty piece is a control token: it ends a passage and is never copied. Without ranks the ids give the order.
  Speller(const std::vector<std::string>& pieces, std::vector<int32_t> ranks, Cut cut);

  std::string_view text(Word word) const {
    if (word < 0 || size_t(word) + 1 >= starts_.size()) return {};
    return std::string_view(bytes_).substr(starts_[word], starts_[word + 1] - starts_[word]);
  }
  // At most `most` words. A text that was cut off somewhere loses its last piece.
  void spell(std::string_view text, bool cut_off, size_t most, std::vector<Word>& out) const;
  uint64_t name() const { return name_; }
  size_t bytes() const;

 private:
  Word find(std::string_view piece) const;
  int32_t rank(std::string_view piece) const;
  size_t piece_end(std::string_view text, size_t at) const;
  void merge(std::string_view piece, std::vector<Word>& out) const;

  std::string bytes_;
  std::vector<uint32_t> starts_;
  std::vector<int32_t> ranks_;
  std::vector<Word> table_;
  Cut cut_;
  uint64_t name_;
};

// The marks of a text: what is left without blanks, line ends, backslashes, and the line numbers and diff signs in front
// of a line. A passage has the same marks in a file, in a numbered listing, in a diff and inside a JSON string.
class Gist {
 public:
  static constexpr int kMost = 12;  // marks one byte can settle: the digits held back, and itself
  int byte(uint8_t c, uint8_t* marks);

 private:
  enum class At : uint8_t { kBody, kLineStart, kNumber, kArrow1, kArrow2, kAfterNumber };
  int settle(uint8_t* marks);
  At at_ = At::kBody;
  bool slash_ = false;
  uint8_t held_[kMost - 1] = {};
  uint8_t held_count_ = 0;
};

// How far a text has been read: enough to go on, and the hash of its last marks.
struct Reading {
  static constexpr int kMostSpan = 16;
  Gist gist;
  std::array<uint32_t, kMostSpan> ring{};
  uint32_t slot = 0;  // where the oldest of them stands
  uint32_t run = 0;   // marks since the last control token
  uint64_t hash = 0;
};

// A stretch of a chat and where its marks are. Once full it never changes and is shared by every chat that begins the same way.
struct Block {
  static constexpr int kWords = 2048;
  static constexpr int kHeads = 4096;
  std::shared_ptr<const Block> before;
  uint64_t name = 0;  // of the chat up to the end of this block
  Reading after;
  int size = 0;
  std::array<Word, kWords> words;
  // Places are kept as the word's number plus one, with four bits of its key above.
  std::array<uint16_t, kWords> older;
  std::array<uint16_t, kHeads> newest{};
};

// What a saved chat keeps: its last full block, which keeps the ones before it.
using Chat = std::shared_ptr<const Block>;
size_t live_blocks();
// The blocks some chat still holds that these words begin with. Files nothing: null when there are none.
Chat held_chat(std::span<const Word> words, uint64_t speller);

struct Draft {
  std::vector<Word> words;
  size_t at = 0;     // where in the chat they stand
  size_t left = 0;   // words until the passage ends, as far as the lane looked
  bool own = false;  // from the running answer
};

// The chance that a copied word stands, by how long the passage has held. An edit keeps nearly every word and an essay
// hardly one, so one trust for the whole answer moves with every word it writes beside a passage, copied or not:
// nothing is tried out to learn it, and one broken round counts as one broken word.
class Odds {
 public:
  enum Kind { kSame, kFoundAgain, kLongFoundAgain, kRewritten, kSeam, kKinds };
  static constexpr int kSteps = 10;
  Odds();
  double holds(Kind kind, int agreed) const;
  void saw(Kind kind, int agreed, bool held, double weight = 1);

 private:
  static int step(int agreed);
  double trust_;
  std::array<std::array<double, kSteps>, kKinds> own_{};  // what one kind and length adds to it
};

// What rounds cost on this Mac, and which one is expected to bring the most words a millisecond.
class Price {
 public:
  Price(std::vector<int> widths, const std::map<int, double>& costs_ms, bool steady);
  // Rows of the copied round to run, or 0. `stands[k]` is the chance that the first k+1 words of the draft all stand.
  int choose(std::span<const double> stands, int most_rows);
  void copied(int rows, int kept, std::optional<double> ms);
  void ordinary(int words, std::optional<double> ms);
  std::map<int, double> costs_ms() const;
  double saved_ms() const { return saved_ms_; }

 private:
  // The last few times of one kind of round. None is shorter than the round costs and many are longer, so a low one counts.
  struct Timed {
    static constexpr int kSamples = 7;
    std::array<double, kSamples> last{};
    int count = 0;
    void add(double value) { last[count++ % kSamples] = value; }
    double get(double otherwise) const;
  };
  double ratio(int rows) const;
  double ordinary_words(double beside) const;

  // What a width is expected to bring: words, and words an ordinary round's time at its cost so far and at the usual one.
  struct Look {
    int rows;
    double kept, rate, hoped;
  };

  std::vector<int> widths_;
  std::map<int, Timed> costs_;  // a copied round's time over an ordinary round's
  std::vector<Look> looks_;
  Timed ordinary_ms_, way_back_;
  double told_ms_ = 0;  // an ordinary round as the caller knows it: only the ratios to it count
  // A busy Mac can make a width look dear, and while it is not taken nothing says otherwise. It is timed again when the
  // rounds it was passed over in would have gained many times as much at its usual cost as one more try can lose.
  struct Doubt {
    double missed = 0, times = 1;  // doubled by every try that changed nothing
  };
  std::map<int, Doubt> doubts_;
  double seemed_ = 0;  // what the width that is timed again seemed to cost
  // The words of ordinary rounds as a line over how many of the passage beside them were expected to stand: the
  // drafter, too, does better where the text repeats.
  double rounds_ = 0, words_ = 0, beside_ = 0, beside_squared_ = 0, beside_words_ = 0;
  double expected_ = 0;  // that number at the last look
  int seen_ = 0;
  bool steady_, after_copy_ = false;
  double saved_ms_ = 0;
};

class Lane {
 public:
  Lane(std::vector<int> widths, const std::map<int, double>& costs_ms, std::shared_ptr<const Speller> speller,
       Word control, bool steady);

  void read(std::span<const Word> chat);
  void wrote(std::span<const Word> words);
  std::optional<Draft> propose(int most_rows);
  void result(int rows, int kept, std::optional<double> ms);
  void ordinary(int words, std::optional<double> ms);
  void rewind(size_t words);
  Chat chat() const { return shared_; }

  size_t size() const { return whole_.size() * Block::kWords + tail_->size; }
  size_t answer_from() const { return answer_from_; }
  Word word(size_t at) const {
    const size_t n = at / Block::kWords;
    return (n < whole_.size() ? *whole_[n] : *tail_).words[at % Block::kWords];
  }
  // Where the passage goes on after the answer's last word, and for how many words both have agreed.
  std::pair<size_t, int> passage() const { return {on_ ? source_.at + 1 : 0, on_ ? agreed_ : 0}; }
  const std::vector<Word>& expected() const { return forecast_; }
  // The kind of the first expected word and how long the passage had held.
  std::pair<int, int> standing() const {
    const auto [kind, agreed] = standing(0);
    return {int(kind), agreed};
  }

  struct Counts {
    int rounds = 0, offers = 0, own_rounds = 0, rewritten_rounds = 0, found_again = 0;
    long drafted = 0, kept = 0, own_kept = 0;
    std::map<int, std::pair<int, long>> by_rows;  // rounds, kept words
  };
  const Counts& counts() const { return counts_; }
  const Price& price() const { return price_; }

 private:
  // A place inside the text, between two bytes of a word.
  struct Place {
    size_t at = 0;
    uint32_t byte = 0;
  };
  // Reads the marks of the text from a place on, and keeps what it wrote since the last one.
  struct Reader {
    Place next;
    size_t at = 0;  // the word its last mark stands in
    Gist gist;
    std::string gap;
    std::array<uint8_t, Gist::kMost> ready{};
    uint8_t ready_count = 0, ready_from = 0;
  };
  // How the answer writes what the source holds.
  struct Writing {
    bool from_json = false, to_json = false;
    bool learnt = false;       // from a line end both have written
    bool drop_number = false;  // the source numbers its lines, the answer does not
    size_t cut = 0;            // characters of the source's margin the answer leaves out
    std::string add;           // and what it puts there
    bool same() const { return !from_json && !to_json && !cut && add.empty() && !drop_number; }
  };
  struct Trail {
    std::vector<uint32_t> marks;
    std::vector<Place> places;
  };

  bool is_control(Word word) const;
  std::optional<uint64_t> file(Word word, Reading& reading) const;
  void append(Word word);
  void adopt(std::shared_ptr<const Block> block);
  void start_tail();

  void trail(size_t end, Trail& out) const;
  template <class Seen> void candidates(uint64_t key, Seen&& seen) const;
  void find();
  void take(size_t source_end, int marks);
  std::optional<uint32_t> next_mark(Reader& reader, size_t end) const;
  bool follow(size_t at, uint32_t from);
  void learn(const std::string& source_gap, const std::string& own_gap);
  void lose();
  void quotes(std::string_view text);
  bool raw_place(size_t& at) const;
  Writing guess() const;
  bool render(const Writing& writing, size_t most, std::string& out) const;
  void forecast(size_t most);
  std::pair<Odds::Kind, int> standing(size_t ahead) const;
  size_t turn(size_t ahead, size_t words) const;
  bool turns(size_t ahead, int agreed) const;

  std::shared_ptr<const Speller> speller_;
  Word control_;
  uint32_t span_;
  uint64_t drop_;  // the hash base to the power of the span

  Chat shared_;
  std::vector<const Block*> whole_;
  std::unique_ptr<Block> tail_;
  Reading reading_;
  size_t answer_from_ = 0;

  bool on_ = false;
  Reader source_, own_;
  Writing writing_;
  size_t own_from_ = 0;  // where the answer began to agree
  int agreed_ = 0;       // words in a row that went the passage's way
  int since_again_ = -1;  // words since it was found again after a small change, or -1
  bool again_long_ = false;
  size_t lost_at_ = 0, lost_when_ = 0;
  int lost_agreed_ = -1;

  // The answer's last string that was opened the way a tool call opens one.
  bool quoted_ = false, quote_slash_ = false;
  uint8_t before_quote_ = 0;
  size_t quoted_at_ = 0;

  // What the lane expected at the last look, and how much of it has come.
  std::vector<Word> forecast_;
  size_t forecast_next_ = 0, forecast_at_ = 0;
  int forecast_agreed_ = 0, forecast_again_ = -1;
  bool forecast_again_long_ = false, rewritten_ = false;
  std::vector<double> stands_;
  // A row of a table goes on like the row above it as far as the value and no further. How often a passage went another
  // way behind the same word, and behind the same three, less the times it went on.
  std::array<int8_t, 1024> turns_{};
  // A copied round may write nothing at all, when a grammar throws the model's own word away as well. The same draft
  // would come again for ever: not again at that place.
  size_t offered_at_ = 0, dud_at_ = SIZE_MAX;

  Odds odds_;
  Price price_;
  std::vector<int> widths_;
  Counts counts_;
  Trail own_trail_, source_trail_;
};

}  // namespace mtplx_engine::copying
