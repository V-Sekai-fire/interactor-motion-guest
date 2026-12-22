#include "qwen_tokenizer.h"

#include <algorithm>
#include <climits>
#include <cstdio>

namespace motion {

namespace {

struct Codepoint {
	uint32_t value;
	size_t at; // byte offset
};

bool decode(std::string_view s, std::vector<Codepoint> &out) {
	for (size_t i = 0; i < s.size();) {
		const auto b = [&](size_t k) { return uint32_t(static_cast<unsigned char>(s[k])); };
		const uint32_t c = b(i);
		const size_t n = c < 0x80 ? 1 : c >= 0xc2 && c < 0xe0 ? 2 : c >= 0xe0 && c < 0xf0 ? 3 : c >= 0xf0 && c < 0xf5 ? 4 : 0;
		if (n == 0 || i + n > s.size()) {
			return false;
		}
		uint32_t v = n == 1 ? c : c & (0xffu >> (n + 1));
		for (size_t k = 1; k < n; ++k) {
			if ((b(i + k) & 0xc0) != 0x80) {
				return false;
			}
			v = v << 6 | (b(i + k) & 0x3f);
		}
		// Overlong forms, surrogates and values past U+10FFFF.
		if ((n == 3 && v < 0x800) || (n == 4 && v < 0x10000) || (v >= 0xd800 && v < 0xe000) || v > 0x10ffff) {
			return false;
		}
		out.push_back({ v, i });
		i += n;
	}
	return true;
}

bool in_ranges(const std::vector<int32_t> &r, uint32_t c) {
	size_t lo = 0, hi = r.size() / 2;
	while (lo < hi) {
		const size_t mid = (lo + hi) / 2;
		if (uint32_t(r[mid * 2 + 1]) < c) {
			lo = mid + 1;
		} else {
			hi = mid;
		}
	}
	return lo < r.size() / 2 && uint32_t(r[lo * 2]) <= c;
}

// Unicode White_Space.
bool is_space(uint32_t c) {
	return (c >= 9 && c <= 13) || c == 0x20 || c == 0x85 || c == 0xa0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200a) ||
			c == 0x2028 || c == 0x2029 || c == 0x202f || c == 0x205f || c == 0x3000;
}

bool is_newline(uint32_t c) {
	return c == '\r' || c == '\n';
}

} // namespace

bool QwenTokenizer::encode(std::string_view text, std::vector<int32_t> &ids, std::string &err) const {
	ids.clear();
	std::vector<Codepoint> all;
	if (!decode(text, all)) {
		err = "the prompt is not UTF-8";
		return false;
	}
	for (const Codepoint &c : all) {
		if (in_ranges(unstable, c.value)) {
			char hex[16];
			std::snprintf(hex, sizeof hex, "U+%04X", unsigned(c.value));
			err = std::string("the prompt holds ") + hex + ", which NFC may change: pass the prompt in composed form (NFC)";
			return false;
		}
	}

	std::vector<int32_t> word;
	const auto bpe = [&](std::string_view w) {
		word.clear();
		for (const char ch : w) {
			word.push_back(bytes[static_cast<unsigned char>(ch)]);
		}
		while (word.size() > 1) {
			int32_t best_rank = INT_MAX, joined = 0;
			size_t best = 0;
			for (size_t i = 0; i + 1 < word.size(); ++i) {
				size_t lo = 0, hi = merges.size() / 4;
				while (lo < hi) {
					const size_t mid = (lo + hi) / 2;
					const int32_t *m = &merges[mid * 4];
					if (m[0] < word[i] || (m[0] == word[i] && m[1] < word[i + 1])) {
						lo = mid + 1;
					} else {
						hi = mid;
					}
				}
				const int32_t *m = lo < merges.size() / 4 ? &merges[lo * 4] : nullptr;
				if (m && m[0] == word[i] && m[1] == word[i + 1] && m[2] < best_rank) {
					best_rank = m[2];
					joined = m[3];
					best = i;
				}
			}
			if (best_rank == INT_MAX) {
				break;
			}
			word[best] = joined;
			word.erase(word.begin() + long(best) + 1);
		}
		ids.insert(ids.end(), word.begin(), word.end());
	};

	// The tokenizer's Split pattern, alternative by alternative:
	//   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}
	//   | ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
	const auto split = [&](std::string_view part) {
		std::vector<Codepoint> cp;
		decode(part, cp);
		const size_t n = cp.size();
		const auto letter = [&](size_t i) { return i < n && in_ranges(letters, cp[i].value); };
		const auto number = [&](size_t i) { return i < n && in_ranges(numbers, cp[i].value); };
		const auto space = [&](size_t i) { return i < n && is_space(cp[i].value); };
		const auto newline = [&](size_t i) { return i < n && is_newline(cp[i].value); };
		const auto symbol = [&](size_t i) { return i < n && !space(i) && !letter(i) && !number(i); };
		// U+017F folds to s.
		const auto lower = [&](size_t i) -> uint32_t {
			const uint32_t c = i < n ? cp[i].value : 0;
			return c >= 'A' && c <= 'Z' ? c + 32 : c == 0x17f ? 's' : c;
		};
		for (size_t i = 0; i < n;) {
			size_t e = i;
			if (cp[i].value == '\'') {
				const uint32_t a = lower(i + 1), b = lower(i + 2);
				if (a == 's' || a == 't' || a == 'm' || a == 'd') {
					e = i + 2;
				} else if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) {
					e = i + 3;
				}
			}
			if (e == i && (letter(i) || (!newline(i) && !number(i) && letter(i + 1)))) {
				for (e = i + 1; letter(e); ++e) {
				}
			}
			if (e == i && number(i)) {
				e = i + 1;
			}
			if (e == i && (symbol(i) || (cp[i].value == ' ' && symbol(i + 1)))) {
				for (e = i + 1; symbol(e); ++e) {
				}
				for (; newline(e); ++e) {
				}
			}
			if (e == i) { // white space
				size_t run = i, last_newline = n;
				for (; space(run); ++run) {
					if (newline(run)) {
						last_newline = run;
					}
				}
				if (last_newline != n) {
					e = last_newline + 1;
				} else {
					e = run == n || run == i + 1 ? run : run - 1;
				}
			}
			const size_t from = cp[i].at, to = e < n ? cp[e].at : part.size();
			bpe(part.substr(from, to - from));
			i = e;
		}
	};

	while (!text.empty()) {
		size_t at = std::string_view::npos, which = 0;
		for (size_t k = 0; k < special.size(); ++k) {
			const size_t p = text.find(special[k]);
			if (p < at) {
				at = p;
				which = k;
			}
		}
		split(text.substr(0, at));
		if (at == std::string_view::npos) {
			break;
		}
		ids.push_back(special_ids[which]);
		text.remove_prefix(at + special[which].size());
	}
	if (ids.size() + 1 > max_length) {
		ids.resize(max_length - 1);
	}
	ids.push_back(end);
	return true;
}

} // namespace motion
