// Byte-level BPE tokenizer for Inkling (o200k-style split regex, tiktoken ranks).
#pragma once
#include <string>
#include <unordered_map>
#include <vector>

namespace inkling {

class Tokenizer {
 public:
  explicit Tokenizer(const std::string& pack_dir);
  ~Tokenizer();
  // specials: text like "<|end_message|>" becomes that special token; otherwise it is plain text
  // (what user-supplied content needs, so it cannot forge message boundaries).
  std::vector<int> encode(const std::string& text, bool specials = true) const;
  std::string decode(const std::vector<int>& ids) const;
  std::string piece(int id) const;  // bytes of one token (special tokens as text)
  int special(const std::string& name) const;  // "<|end_message|>" -> id
  bool is_special(int id) const { return id_to_special_.count(id) > 0; }

  // Prompt for one user message, as the pack's chat template renders it.
  std::vector<int> chat_prompt(const std::string& user, const std::string& effort = "0.9") const;

 private:
  void bpe(const std::string& piece, std::vector<int>& out) const;
  std::unordered_map<std::string, int> ranks_;
  std::vector<std::string> bytes_;  // id -> bytes (regular tokens)
  std::unordered_map<std::string, int> special_;
  std::unordered_map<int, std::string> id_to_special_;
  void* regex_ = nullptr;  // URegularExpression*
};

}  // namespace inkling
