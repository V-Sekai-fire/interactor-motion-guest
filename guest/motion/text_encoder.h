// Kimodo's text encoder: Qwen3-Embedding-0.6B with the LoRA and projector of
// ubaada/kimodo-qwen3-0.6b-adapter, distilled from the LLM2Vec Llama-3-8B
// encoder Kimodo was trained with. A prompt becomes the 4096 floats that
// Kimodo's embed_text layers read. The same source runs in motion.elf on
// ggml-rd and in tools/motion_native on the CPU; motion_io.h is what differs.
//
// The weights are one GGUF, written by tools/convert_text_encoder.exs.
#pragma once

#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "qwen_tokenizer.h"

namespace motion {

// The tokenizer alone, from the same file.
bool load_tokenizer(const std::string &path, QwenTokenizer &tokenizer, std::string &err);

class TextEncoder {
public:
	static constexpr int kWidth = 4096; // of the embedding

	static std::unique_ptr<TextEncoder> load(const std::string &path, std::string &err);
	~TextEncoder();
	TextEncoder(const TextEncoder &) = delete;
	TextEncoder &operator=(const TextEncoder &) = delete;

	// kWidth floats; a blank prompt is all zeros, as in the reference.
	bool encode(std::string_view prompt, std::vector<float> &embedding, std::string &err) const;
	size_t device_bytes() const;

private:
	TextEncoder();
	struct Impl;
	std::unique_ptr<Impl> impl_;
};

} // namespace motion
