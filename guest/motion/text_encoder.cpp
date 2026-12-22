#include "text_encoder.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <stdexcept>

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "motion_io.h"

namespace motion {

namespace {

constexpr int kLayers = 28, kHidden = 1024, kHeadDim = 128, kHeads = 16, kKvHeads = 8, kRepeat = kHeads / kKvHeads;
constexpr int kFeedForward = 3072, kLoraRank = 32, kProjector = 2048;
constexpr float kRmsEps = 1e-6f, kLayerNormEps = 1e-5f, kRopeBase = 1e6f;
// Layers per submit: the state (a few hundred KB) comes back between them, so
// no submit holds a slow GPU for the whole pass.
constexpr int kLayersPerSubmit = 7;
constexpr size_t kTensorsPerLayer = 96;

struct GgufFree {
	void operator()(gguf_context *g) const { gguf_free(g); }
};
struct ContextFree {
	void operator()(ggml_context *c) const { ggml_free(c); }
};
struct AllocFree {
	void operator()(ggml_gallocr *a) const { ggml_gallocr_free(a); }
};
using Context = std::unique_ptr<ggml_context, ContextFree>;

} // namespace

struct TextEncoder::Impl {
	std::string path;
	QwenTokenizer tokenizer;
	uint64_t embedding_at = 0; // of token_embd's rows in the file
	int64_t vocabulary = 0;
	float lora_scale = 0.f;
	bool widen = false;
	Context weights;
	ggml_backend_t backend = nullptr;
	ggml_backend_buffer_t buffer = nullptr;

	~Impl() {
		if (buffer) ggml_backend_buffer_free(buffer);
		if (backend) ggml_backend_free(backend);
	}

	ggml_tensor *weight(const std::string &name, int64_t ne0, int64_t ne1 = 1) const {
		ggml_tensor *t = ggml_get_tensor(weights.get(), name.c_str());
		if (t == nullptr || t->ne[0] != ne0 || t->ne[1] != ne1) {
			throw std::runtime_error(path + ": " + name + (t ? " has another shape" : " is missing"));
		}
		return t;
	}

	ggml_tensor *multiply(ggml_context *ctx, ggml_tensor *w, ggml_tensor *x) const {
		// ggml-cpu would round x to BF16 to match a BF16 matrix; ggml-rd's kernel does not.
		ggml_tensor *y = ggml_mul_mat(ctx, widen && w->type != GGML_TYPE_F32 ? ggml_cast(ctx, w, GGML_TYPE_F32) : w, x);
		ggml_mul_mat_set_prec(y, GGML_PREC_F32);
		return y;
	}

	// W x + scale B (A x): the LoRA stays apart, so the file holds the published values bit for bit.
	ggml_tensor *lora_linear(ggml_context *ctx, const std::string &name, ggml_tensor *x, int64_t out) const {
		const int64_t in = x->ne[0];
		ggml_tensor *delta = multiply(ctx, weight(name + ".lora_a", in, kLoraRank), x);
		delta = multiply(ctx, weight(name + ".lora_b", kLoraRank, out), delta);
		return ggml_add(ctx, multiply(ctx, weight(name + ".weight", in, out), x), ggml_scale(ctx, delta, lora_scale));
	}

	ggml_tensor *rms_norm(ggml_context *ctx, ggml_tensor *x, const std::string &name) const {
		return ggml_mul(ctx, ggml_rms_norm(ctx, x, kRmsEps), weight(name, x->ne[0]));
	}

	ggml_tensor *layer(ggml_context *ctx, ggml_tensor *x, ggml_tensor *positions, int index) const {
		const std::string p = "blk." + std::to_string(index) + ".";
		const int64_t seq = x->ne[1];
		ggml_tensor *h = rms_norm(ctx, x, p + "attn_norm.weight");
		ggml_tensor *q = ggml_reshape_3d(ctx, lora_linear(ctx, p + "attn_q", h, kHeads * kHeadDim), kHeadDim, kHeads, seq);
		ggml_tensor *k = ggml_reshape_3d(ctx, lora_linear(ctx, p + "attn_k", h, kKvHeads * kHeadDim), kHeadDim, kKvHeads, seq);
		ggml_tensor *v = lora_linear(ctx, p + "attn_v", h, kKvHeads * kHeadDim);
		const auto rope = [&](ggml_tensor *t) {
			return ggml_rope_ext(ctx, t, positions, nullptr, kHeadDim, GGML_ROPE_TYPE_NEOX, 0, kRopeBase, 1, 0, 1, 0, 0);
		};
		q = rope(rms_norm(ctx, q, p + "attn_q_norm.weight"));
		k = rope(rms_norm(ctx, k, p + "attn_k_norm.weight"));
		// Two query heads share a key/value head: [.., .., 2, 8] against [.., .., 1, 8] broadcasts.
		q = ggml_permute(ctx, ggml_reshape_4d(ctx, q, kHeadDim, kRepeat, kKvHeads, seq), 0, 2, 3, 1);
		k = ggml_permute(ctx, ggml_reshape_4d(ctx, k, kHeadDim, 1, kKvHeads, seq), 0, 2, 3, 1);
		v = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, v, kHeadDim, 1, kKvHeads, seq), 1, 2, 3, 0));
		ggml_tensor *a = ggml_scale(ctx, multiply(ctx, k, q), 1.f / std::sqrt(float(kHeadDim)));
		a = multiply(ctx, v, ggml_soft_max(ctx, ggml_diag_mask_inf(ctx, a, 0)));
		a = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, a, 0, 3, 1, 2)), kHeads * kHeadDim, seq);
		x = ggml_add(ctx, x, lora_linear(ctx, p + "attn_output", a, kHidden));
		h = rms_norm(ctx, x, p + "ffn_norm.weight");
		ggml_tensor *gate = ggml_silu(ctx, lora_linear(ctx, p + "ffn_gate", h, kFeedForward));
		h = ggml_mul(ctx, gate, lora_linear(ctx, p + "ffn_up", h, kFeedForward));
		return ggml_add(ctx, x, lora_linear(ctx, p + "ffn_down", h, kHidden));
	}

	// The last token's state, normed and scaled to length 1, through the
	// projector: linear, LayerNorm, GELU, twice, then a linear.
	ggml_tensor *head(ggml_context *ctx, ggml_tensor *x) const {
		x = rms_norm(ctx, x, "output_norm.weight");
		x = ggml_scale(ctx, ggml_rms_norm(ctx, x, 0.f), 1.f / std::sqrt(float(kHidden)));
		const auto linear = [&](const std::string &n, int64_t out) {
			x = ggml_add(ctx, multiply(ctx, weight(n + ".weight", x->ne[0], out), x), weight(n + ".bias", out));
		};
		const auto norm_gelu = [&](const std::string &n) {
			x = ggml_mul(ctx, ggml_norm(ctx, x, kLayerNormEps), weight(n + ".weight", x->ne[0]));
			x = ggml_gelu_erf(ctx, ggml_add(ctx, x, weight(n + ".bias", x->ne[0])));
		};
		linear("proj.0", kProjector);
		norm_gelu("proj.1");
		linear("proj.4", kProjector);
		norm_gelu("proj.5");
		linear("proj.8", kWidth);
		return x;
	}

	// One graph over `state` ([tokens][kHidden]), replaced by the result.
	void run(std::vector<float> &state, const std::function<ggml_tensor *(ggml_context *, ggml_tensor *, ggml_tensor *)> &build) const {
		const size_t tensors = kLayersPerSubmit * kTensorsPerLayer;
		const int64_t seq = int64_t(state.size()) / kHidden;
		Context ctx(ggml_init({ tensors * ggml_tensor_overhead() + ggml_graph_overhead_custom(tensors, false), nullptr, true }));
		if (!ctx) {
			throw std::runtime_error("the text encoder's graph context did not allocate");
		}
		ggml_tensor *x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, kHidden, seq);
		ggml_tensor *positions = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, seq);
		ggml_set_input(x);
		ggml_set_input(positions);
		ggml_tensor *out = build(ctx.get(), x, positions);
		ggml_set_output(out);
		ggml_cgraph *graph = ggml_new_graph_custom(ctx.get(), tensors, false);
		ggml_build_forward_expand(graph, out);
		std::unique_ptr<ggml_gallocr, AllocFree> alloc(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)));
		if (!alloc || !ggml_gallocr_alloc_graph(alloc.get(), graph)) {
			throw std::runtime_error("the text encoder's graph did not allocate");
		}
		ggml_backend_tensor_set(x, state.data(), 0, state.size() * sizeof(float));
		if (positions->buffer != nullptr) { // the head reads none
			std::vector<int32_t> index(static_cast<size_t>(seq));
			for (size_t i = 0; i < index.size(); ++i) {
				index[i] = int32_t(i);
			}
			ggml_backend_tensor_set(positions, index.data(), 0, index.size() * sizeof(int32_t));
		}
		if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
			throw std::runtime_error("the text encoder's graph failed");
		}
		state.resize(size_t(ggml_nelements(out)));
		ggml_backend_tensor_get(out, state.data(), 0, state.size() * sizeof(float));
	}
};

namespace {

struct File {
	std::string path;
	std::unique_ptr<gguf_context, GgufFree> gguf;
	Context index; // every tensor's name, type and shape, no data

	int64_t key(const char *name, gguf_type type) const {
		const int64_t k = gguf_find_key(gguf.get(), name);
		return k >= 0 && gguf_get_kv_type(gguf.get(), k) == type ? k : -1;
	}
	uint64_t offset(const char *name) const {
		return gguf_get_data_offset(gguf.get()) + gguf_get_tensor_offset(gguf.get(), gguf_find_tensor(gguf.get(), name));
	}
};

bool open_file(const std::string &path, File &f, std::string &err) {
	f.path = path;
	ggml_context *raw = nullptr;
	f.gguf.reset(motion_io::gguf_open(path, { true, &raw }));
	f.index.reset(raw);
	if (!f.gguf || !f.index) {
		err = path + ": the text encoder's GGUF did not parse";
		return false;
	}
	const int64_t arch = f.key("general.architecture", GGUF_TYPE_STRING);
	if (arch < 0 || std::string_view(gguf_get_val_str(f.gguf.get(), arch)) != "kimodo-qwen3-text") {
		err = path + ": not a Kimodo Qwen3 text encoder";
		return false;
	}
	const int64_t format = f.key("kimodo.format_version", GGUF_TYPE_UINT32);
	if (format < 0 || gguf_get_val_u32(f.gguf.get(), format) != 1) {
		err = path + ": unsupported kimodo.format_version";
		return false;
	}
	return true;
}

bool read_tokenizer(const File &f, QwenTokenizer &t, std::string &err) {
	const gguf_context *g = f.gguf.get();
	const int64_t length = f.key("kimodo.max_length", GGUF_TYPE_UINT32), end = f.key("tokenizer.end", GGUF_TYPE_UINT32),
				  special = f.key("tokenizer.special", GGUF_TYPE_ARRAY), special_ids = f.key("tokenizer.special_ids", GGUF_TYPE_ARRAY);
	if (length < 0 || end < 0 || special < 0 || special_ids < 0 || gguf_get_arr_type(g, special) != GGUF_TYPE_STRING ||
			gguf_get_arr_type(g, special_ids) != GGUF_TYPE_INT32 || gguf_get_arr_n(g, special) != gguf_get_arr_n(g, special_ids)) {
		err = f.path + ": incomplete tokenizer metadata";
		return false;
	}
	t.max_length = gguf_get_val_u32(g, length);
	t.end = int32_t(gguf_get_val_u32(g, end));
	const auto *ids = static_cast<const int32_t *>(gguf_get_arr_data(g, special_ids));
	for (size_t i = 0; i < gguf_get_arr_n(g, special); ++i) {
		t.special.emplace_back(gguf_get_arr_str(g, special, i));
		t.special_ids.push_back(ids[i]);
	}
	for (auto [name, table] : { std::pair{ "tokenizer.bytes", &t.bytes }, std::pair{ "tokenizer.merges", &t.merges },
				 std::pair{ "tokenizer.letters", &t.letters }, std::pair{ "tokenizer.numbers", &t.numbers },
				 std::pair{ "tokenizer.unstable", &t.unstable } }) {
		const ggml_tensor *s = ggml_get_tensor(f.index.get(), name);
		if (s == nullptr || s->type != GGML_TYPE_I32) {
			err = f.path + ": no I32 " + name;
			return false;
		}
		table->resize(size_t(ggml_nelements(s)));
		if (!motion_io::read_range(f.path, f.offset(name), ggml_nbytes(s), table->data())) {
			err = f.path + ": " + name + " did not read";
			return false;
		}
	}
	if (t.bytes.size() != 256 || t.max_length < 2) {
		err = f.path + ": incomplete tokenizer";
		return false;
	}
	return true;
}

} // namespace

bool load_tokenizer(const std::string &path, QwenTokenizer &tokenizer, std::string &err) {
	File f;
	return open_file(path, f, err) && read_tokenizer(f, tokenizer, err);
}

TextEncoder::TextEncoder() : impl_(new Impl) {}
TextEncoder::~TextEncoder() = default;

size_t TextEncoder::device_bytes() const {
	return impl_->buffer ? ggml_backend_buffer_get_size(impl_->buffer) : 0;
}

std::unique_ptr<TextEncoder> TextEncoder::load(const std::string &path, std::string &err) {
	std::unique_ptr<TextEncoder> encoder(new TextEncoder);
	Impl &m = *encoder->impl_;
	m.path = path;
	const auto fail = [&](const char *why) {
		err = path + ": " + why;
		return nullptr;
	};
	File f;
	if (!open_file(path, f, err) || !read_tokenizer(f, m.tokenizer, err)) {
		return nullptr;
	}
	const int64_t scale = f.key("kimodo.lora_scale", GGUF_TYPE_FLOAT32);
	if (scale < 0) {
		return fail("no kimodo.lora_scale");
	}
	m.lora_scale = gguf_get_val_f32(f.gguf.get(), scale);

	// The token embedding stays in the file (a prompt reads its own rows);
	// every other weight goes to the device.
	m.weights.reset(ggml_init({ size_t(gguf_get_n_tensors(f.gguf.get())) * ggml_tensor_overhead(), nullptr, true }));
	for (ggml_tensor *s = ggml_get_first_tensor(f.index.get()); s != nullptr; s = ggml_get_next_tensor(f.index.get(), s)) {
		const std::string_view name = ggml_get_name(s);
		if (name == "token_embd.weight") {
			if (s->type != GGML_TYPE_BF16 || s->ne[0] != kHidden) {
				return fail("token_embd.weight is not BF16 rows of the model's width");
			}
			m.embedding_at = f.offset(ggml_get_name(s));
			m.vocabulary = s->ne[1];
		} else if (!name.starts_with("tokenizer.")) {
			ggml_set_name(ggml_dup_tensor(m.weights.get(), s), ggml_get_name(s));
		}
	}
	if (m.vocabulary == 0) {
		return fail("no token_embd.weight");
	}
	m.backend = motion_io::rd_backend();
	if (m.backend == nullptr) {
		return fail("no ggml device");
	}
	m.widen = ggml_backend_dev_type(ggml_backend_get_device(m.backend)) == GGML_BACKEND_DEVICE_TYPE_CPU;
	m.buffer = motion_io::upload_tensors(path, f.gguf.get(), m.weights.get(), motion_io::rd_buft(), err);
	return m.buffer != nullptr ? std::move(encoder) : nullptr;
}

bool TextEncoder::encode(std::string_view prompt, std::vector<float> &embedding, std::string &err) const {
	const Impl &m = *impl_;
	if (prompt.find_first_not_of(" \t\r\n\v\f") == std::string_view::npos) {
		embedding.assign(kWidth, 0.f);
		return true;
	}
	std::vector<int32_t> ids;
	if (!m.tokenizer.encode(prompt, ids, err)) {
		return false;
	}
	std::vector<float> state(ids.size() * kHidden);
	std::vector<uint16_t> row(kHidden);
	const size_t row_bytes = row.size() * sizeof(uint16_t);
	for (size_t i = 0; i < ids.size(); ++i) {
		if (ids[i] < 0 || ids[i] >= m.vocabulary ||
				!motion_io::read_range(m.path, m.embedding_at + uint64_t(ids[i]) * row_bytes, row_bytes, row.data())) {
			err = m.path + ": the embedding of token " + std::to_string(ids[i]) + " did not read";
			return false;
		}
		ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t *>(row.data()), &state[i * kHidden], kHidden);
	}
	try {
		for (int first = 0; first < kLayers; first += kLayersPerSubmit) {
			m.run(state, [&](ggml_context *ctx, ggml_tensor *x, ggml_tensor *positions) {
				for (int i = first; i < std::min(first + kLayersPerSubmit, kLayers); ++i) {
					x = m.layer(ctx, x, positions, i);
				}
				return x;
			});
		}
		state.erase(state.begin(), state.end() - kHidden);
		m.run(state, [&](ggml_context *ctx, ggml_tensor *x, ggml_tensor *) { return m.head(ctx, x); });
	} catch (const std::exception &e) {
		err = e.what();
		return false;
	}
	for (const float f : state) {
		if (!std::isfinite(f)) {
			err = "the text encoder gave a value that is not finite";
			return false;
		}
	}
	embedding = std::move(state);
	return true;
}

} // namespace motion
