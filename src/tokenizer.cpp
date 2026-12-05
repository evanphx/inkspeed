#include "tokenizer.h"

#include <climits>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include <nlohmann/json.hpp>

#include "files.h"

// Minimal ICU C API (macOS libicucore exports these unversioned).
extern "C" {
typedef uint16_t UChar;
typedef int UErrorCode;
struct URegularExpression;
struct UParseError {
  int32_t line, offset;
  UChar preContext[16], postContext[16];
};
URegularExpression* uregex_open(const UChar* pattern, int32_t len, uint32_t flags, UParseError* pe,
                                UErrorCode* status);
void uregex_close(URegularExpression* re);
void uregex_setText(URegularExpression* re, const UChar* text, int32_t len, UErrorCode* status);
bool uregex_findNext(URegularExpression* re, UErrorCode* status);
int32_t uregex_start(URegularExpression* re, int32_t group, UErrorCode* status);
int32_t uregex_end(URegularExpression* re, int32_t group, UErrorCode* status);
}

namespace inkling {
namespace fs = std::filesystem;
using json = nlohmann::json;

static bool icu_ok(UErrorCode s) { return s <= 0; }

static std::u16string to_u16(const std::string& s) {
  std::u16string out;
  out.reserve(s.size());
  for (size_t i = 0; i < s.size();) {
    uint32_t c = static_cast<unsigned char>(s[i]);
    int n = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : 4;
    if (n == 2) c &= 0x1f;
    else if (n == 3) c &= 0x0f;
    else if (n == 4) c &= 0x07;
    for (int k = 1; k < n && i + k < s.size(); ++k) c = (c << 6) | (s[i + k] & 0x3f);
    i += n;
    if (c >= 0x10000) {
      c -= 0x10000;
      out.push_back(static_cast<char16_t>(0xD800 + (c >> 10)));
      out.push_back(static_cast<char16_t>(0xDC00 + (c & 0x3ff)));
    } else {
      out.push_back(static_cast<char16_t>(c));
    }
  }
  return out;
}

static std::string to_u8(const char16_t* p, size_t n) {
  std::string out;
  for (size_t i = 0; i < n; ++i) {
    uint32_t c = p[i];
    if (c >= 0xD800 && c < 0xDC00 && i + 1 < n) {
      c = 0x10000 + ((c - 0xD800) << 10) + (p[++i] - 0xDC00);
    }
    if (c < 0x80) out += static_cast<char>(c);
    else if (c < 0x800) {
      out += static_cast<char>(0xC0 | (c >> 6));
      out += static_cast<char>(0x80 | (c & 0x3f));
    } else if (c < 0x10000) {
      out += static_cast<char>(0xE0 | (c >> 12));
      out += static_cast<char>(0x80 | ((c >> 6) & 0x3f));
      out += static_cast<char>(0x80 | (c & 0x3f));
    } else {
      out += static_cast<char>(0xF0 | (c >> 18));
      out += static_cast<char>(0x80 | ((c >> 12) & 0x3f));
      out += static_cast<char>(0x80 | ((c >> 6) & 0x3f));
      out += static_cast<char>(0x80 | (c & 0x3f));
    }
  }
  return out;
}

static std::string b64decode(const std::string& in) {
  static int T[256];
  static bool init = false;
  if (!init) {
    for (int& t : T) t = -1;
    const char* a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for (int i = 0; i < 64; ++i) T[static_cast<unsigned char>(a[i])] = i;
    init = true;
  }
  std::string out;
  int val = 0, bits = -8;
  for (unsigned char c : in) {
    if (T[c] < 0) break;
    val = (val << 6) + T[c];
    bits += 6;
    if (bits >= 0) {
      out.push_back(static_cast<char>((val >> bits) & 0xff));
      bits -= 8;
    }
  }
  return out;
}

Tokenizer::Tokenizer(const std::string& dir_s) {
  auto& files = ModelFiles::at(dir_s);
  auto add = [&](const std::string& b, int rank) {
    ranks_[b] = rank;
    if (rank >= static_cast<int>(bytes_.size())) bytes_.resize(rank + 1);
    bytes_[rank] = b;
  };
  auto j = json::parse(files.text("tokenizer.json"));
  if (files.exists("tiktoken/tokenizer.model")) {  // Inkling: tiktoken ranks
    std::istringstream ranks(files.text("tiktoken/tokenizer.model"));
    std::string tok;
    int rank;
    while (ranks >> tok >> rank) add(b64decode(tok), rank);
  } else {
    // Byte-level BPE (Qwen): tokenizer.json's vocab, whose strings spell bytes in GPT-2's
    // byte-to-character map, and whose ids rank merges as tiktoken's do.
    auto& model = j.at("model");
    if (model.value("type", "") != "BPE") throw std::runtime_error("tokenizer.json: not a BPE model");
    std::unordered_map<uint32_t, uint8_t> byte_of;  // GPT-2's bytes_to_unicode, inverted
    for (int b = 0, n = 0; b < 256; ++b) {
      bool printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
      byte_of[printable ? b : 256 + n++] = static_cast<uint8_t>(b);
    }
    for (auto& [text, id] : model.at("vocab").items()) {
      std::string b;
      auto u = to_u16(text);  // (each character is one code point < 0x10000 here)
      for (char16_t c : u) {
        auto it = byte_of.find(c);
        if (it == byte_of.end()) throw std::runtime_error("tokenizer.json: unexpected vocab character");
        b.push_back(static_cast<char>(it->second));
      }
      add(b, id.get<int>());
    }
  }
  for (auto& t : j["added_tokens"]) {
    special_[t["content"].get<std::string>()] = t["id"].get<int>();
    id_to_special_[t["id"].get<int>()] = t["content"].get<std::string>();
  }
  auto pattern = to_u16(j["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"].get<std::string>());
  UParseError pe{};
  UErrorCode st = 0;
  regex_ = uregex_open(reinterpret_cast<const UChar*>(pattern.data()),
                       static_cast<int32_t>(pattern.size()), 0, &pe, &st);
  if (!icu_ok(st)) throw std::runtime_error("ICU regex compile failed: " + std::to_string(st));
}

Tokenizer::~Tokenizer() {
  if (regex_) uregex_close(static_cast<URegularExpression*>(regex_));
}

int Tokenizer::special(const std::string& name) const {
  auto it = special_.find(name);
  if (it == special_.end()) throw std::runtime_error("unknown special token " + name);
  return it->second;
}

// tiktoken's byte-pair merge: repeatedly merge the adjacent pair with the lowest rank.
void Tokenizer::bpe(const std::string& piece, std::vector<int>& out) const {
  if (auto it = ranks_.find(piece); it != ranks_.end()) {
    out.push_back(it->second);
    return;
  }
  std::vector<std::pair<size_t, int>> parts;  // (start, rank of piece[start:next_start+...])
  for (size_t i = 0; i <= piece.size(); ++i) parts.push_back({i, INT_MAX});
  auto rank_of = [&](size_t i) -> int {
    if (i + 2 >= parts.size()) return INT_MAX;
    auto s = piece.substr(parts[i].first, parts[i + 2].first - parts[i].first);
    auto it = ranks_.find(s);
    return it == ranks_.end() ? INT_MAX : it->second;
  };
  for (size_t i = 0; i + 2 < parts.size(); ++i) parts[i].second = rank_of(i);
  while (parts.size() > 2) {
    int best = INT_MAX;
    size_t bi = 0;
    for (size_t i = 0; i + 1 < parts.size(); ++i)
      if (parts[i].second < best) best = parts[i].second, bi = i;
    if (best == INT_MAX) break;
    parts.erase(parts.begin() + bi + 1);
    parts[bi].second = rank_of(bi);
    if (bi > 0) parts[bi - 1].second = rank_of(bi - 1);
  }
  for (size_t i = 0; i + 1 < parts.size(); ++i) {
    auto s = piece.substr(parts[i].first, parts[i + 1].first - parts[i].first);
    out.push_back(ranks_.at(s));
  }
}

std::vector<int> Tokenizer::encode(const std::string& text, bool specials) const {
  std::vector<int> out;
  auto* re = static_cast<URegularExpression*>(regex_);
  auto plain = [&](const std::string& span) {
    if (span.empty()) return;
    auto u = to_u16(span);
    UErrorCode st = 0;
    uregex_setText(re, reinterpret_cast<const UChar*>(u.data()), static_cast<int32_t>(u.size()), &st);
    while (uregex_findNext(re, &st)) {
      int32_t a = uregex_start(re, 0, &st), b = uregex_end(re, 0, &st);
      bpe(to_u8(u.data() + a, b - a), out);
    }
  };
  if (!specials) {
    plain(text);
    return out;
  }
  // Split around special tokens (longest match at the earliest position).
  size_t pos = 0;
  while (pos < text.size()) {
    size_t best = std::string::npos, blen = 0;
    int bid = -1;
    for (auto& [s, id] : special_) {
      auto f = text.find(s, pos);
      if (f != std::string::npos && (f < best || (f == best && s.size() > blen)))
        best = f, blen = s.size(), bid = id;
    }
    if (best == std::string::npos) {
      plain(text.substr(pos));
      break;
    }
    plain(text.substr(pos, best - pos));
    out.push_back(bid);
    pos = best + blen;
  }
  return out;
}

std::string Tokenizer::piece(int id) const {
  if (auto it = id_to_special_.find(id); it != id_to_special_.end()) return it->second;
  if (id >= 0 && id < static_cast<int>(bytes_.size())) return bytes_[id];
  return "";
}

std::string Tokenizer::decode(const std::vector<int>& ids) const {
  std::string s;
  for (int id : ids) s += piece(id);
  return s;
}

std::vector<int> Tokenizer::chat_prompt(const std::string& user, const std::string& effort) const {
  return encode("<|message_system|><|content_text|>Thinking effort level: " + effort +
                "<|end_message|><|message_user|><|content_text|>" + user + "<|end_message|>");
}

}  // namespace inkling
