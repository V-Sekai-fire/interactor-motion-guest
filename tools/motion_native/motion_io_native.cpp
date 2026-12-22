// guest/motion/motion_io.h for motion_native: the text encoder's bytes come
// from files and its graphs run on ggml-cpu, where motion.elf has the pump and
// ggml-rd.
#include "motion_io.h"

#include <algorithm>
#include <fstream>
#include <thread>

#include "ggml-alloc.h"
#include "ggml-cpu.h"

namespace motion_io {

bool read_range(const std::string &path, uint64_t offset, size_t bytes, void *out) {
	std::ifstream in(path, std::ios::binary);
	in.seekg(std::streamoff(offset));
	in.read(static_cast<char *>(out), std::streamsize(bytes));
	return bool(in);
}

gguf_context *gguf_open(const std::string &path, gguf_init_params params) {
	return gguf_init_from_file(path.c_str(), params);
}

ggml_backend_buffer_t upload_tensors(const std::string &path, gguf_context *g, ggml_context *ctx,
		ggml_backend_buffer_type_t buft, std::string &err, size_t *, int *) {
	ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
	if (buffer == nullptr) {
		err = path + ": buffer allocation failed";
		return nullptr;
	}
	for (ggml_tensor *t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
		const uint64_t at = gguf_get_data_offset(g) + gguf_get_tensor_offset(g, gguf_find_tensor(g, ggml_get_name(t)));
		if (!read_range(path, at, ggml_nbytes(t), t->data)) {
			err = path + ": " + ggml_get_name(t) + " did not read";
			ggml_backend_buffer_free(buffer);
			return nullptr;
		}
	}
	return buffer;
}

ggml_backend_t rd_backend() {
	ggml_backend_t backend = ggml_backend_cpu_init();
	// Hardware threads past the cores slow ggml-cpu down.
	ggml_backend_cpu_set_n_threads(backend, int(std::clamp(std::thread::hardware_concurrency() / 2, 1u, 8u)));
	return backend;
}

ggml_backend_buffer_type_t rd_buft() {
	return ggml_backend_cpu_buffer_type();
}

} // namespace motion_io
