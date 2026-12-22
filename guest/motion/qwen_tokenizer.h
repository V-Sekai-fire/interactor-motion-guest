// Qwen3's tokenizer for the text encoder: byte-level BPE over tables that
// tools/convert_text_encoder.exs has already resolved to token ids, so the
// guest holds no strings and builds no hash map (151,387 merges as one sorted
// array of 2.4 MB, searched in place).
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace motion {

struct QwenTokenizer {
	std::vector<int32_t> bytes;  // 256: the token of each single byte
	std::vector<int32_t> merges; // n x (left, right, rank, joined), sorted by (left, right)
	// Sorted, inclusive codepoint ranges: \p{L}, \p{N}, and the codepoints
	// that NFC may change or reorder.
	std::vector<int32_t> letters, numbers, unstable;
	std::vector<std::string> special; // matched verbatim before the BPE
	std::vector<int32_t> special_ids;
	int32_t end = 0;       // <|endoftext|>, closes every prompt; its state is the one pooled
	size_t max_length = 0; // tokens, with the end token

	// The ids Hugging Face's Qwen3 tokenizer gives. False with `err` set for
	// text that is not UTF-8 or that NFC could change: the reference
	// normalises first, this does not, and other tokens must not pass for it.
	bool encode(std::string_view text, std::vector<int32_t> &ids, std::string &err) const;
};

} // namespace motion
