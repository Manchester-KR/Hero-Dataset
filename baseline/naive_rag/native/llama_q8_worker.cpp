#include "llama.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

constexpr uint32_t window = 262144;
constexpr uint32_t default_batch_size = 2048;

int main(int argc, char ** argv) try {
    if (argc != 5) {
        throw std::runtime_error("usage: worker MODEL BACKEND_DIRECTORY MICRO_BATCH_SIZE LAST_LOGITS_ONLY");
    }
    const auto micro_batch = std::stoi(argv[3]);
    const bool last_logits_only = std::string(argv[4]) == "1";
    if (micro_batch != 512 && (micro_batch < 1024 || micro_batch > 10240 || micro_batch % 1024 != 0)) {
        throw std::runtime_error("micro-batch size must be 512 or a multiple of 1024 from 1024 to 10240");
    }
    const auto batch_size = std::max(default_batch_size, static_cast<uint32_t>(micro_batch));
    std::ios::sync_with_stdio(false);
    ggml_backend_load_all_from_path(argv[2]);
    if (ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU) == nullptr) {
        throw std::runtime_error("no CUDA GPU backend was loaded");
    }
    auto model_params = llama_model_default_params();
    model_params.n_gpu_layers = -1;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1], model_params), llama_model_free);
    if (!model) {
        throw std::runtime_error("could not load GGUF model");
    }
    const auto * vocab = llama_model_get_vocab(model.get());
    const auto vocab_size = llama_vocab_n_tokens(vocab);
    auto context_params = llama_context_default_params();
    context_params.n_ctx = window;
    context_params.n_batch = batch_size;
    context_params.n_ubatch = micro_batch;
    context_params.n_seq_max = 1;
    context_params.type_k = GGML_TYPE_Q8_0;
    context_params.type_v = GGML_TYPE_Q8_0;
    context_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    std::unique_ptr<llama_context, decltype(&llama_free)> context(
        llama_init_from_model(model.get(), context_params), llama_free);
    if (!context || llama_n_ctx_seq(context.get()) != window) {
        throw std::runtime_error("could not allocate the 262144-token context");
    }
    auto * memory = llama_get_memory(context.get());
    std::cout << "READY " << vocab_size << '\n' << std::flush;

    std::string command;
    size_t length;
    while (std::cin >> command >> length) {
        if (std::cin.get() != '\n') {
            throw std::runtime_error("missing command newline");
        }
        if (command == "TOKENIZE") {
            std::string prompt(length, '\0');
            std::cin.read(prompt.data(), length);
            std::vector<llama_token> tokens(length + 8);
            auto count = llama_tokenize(vocab, prompt.data(), prompt.size(),
                                        tokens.data(), tokens.size(), false, true);
            if (count <= 0) {
                throw std::runtime_error("GGUF tokenizer failed");
            }
            std::cout << "TOKENS " << count << '\n';
            std::cout.write(reinterpret_cast<const char *>(tokens.data()), count * sizeof(llama_token));
        } else if (command == "PREFILL" || command == "DECODE") {
            if (length == 0 || length > window || (command == "DECODE" && length != 1)) {
                throw std::runtime_error("invalid number of input tokens");
            }
            std::vector<llama_token> tokens(length);
            std::cin.read(reinterpret_cast<char *>(tokens.data()), length * sizeof(llama_token));
            if (command == "PREFILL") {
                llama_memory_clear(memory, true);
            }
            if (llama_memory_seq_pos_max(memory, 0) + 1 + length > window) {
                throw std::runtime_error("request exceeds the context window");
            }
            std::vector<int8_t> output_rows(batch_size, 0);
            for (size_t offset = 0; offset < length; offset += batch_size) {
                auto n = std::min<size_t>(batch_size, length - offset);
                auto batch = llama_batch_get_one(tokens.data() + offset, n);
                if (last_logits_only) {
                    // Only the final position of a request is used for sampling.
                    if (offset + n == length) {
                        output_rows[n - 1] = 1;
                    }
                    batch.logits = output_rows.data();
                }
                const auto result = llama_decode(context.get(), batch);
                if (result != 0) {
                    throw std::runtime_error("llama_decode returned " + std::to_string(result) +
                                             " at request offset " + std::to_string(offset));
                }
                if (command == "PREFILL" && (offset / batch_size) % 8 == 7) {
                    std::cerr << "prefill " << (offset + n) << "/" << length << '\n';
                }
            }
            llama_synchronize(context.get());
            const auto * logits = llama_get_logits_ith(context.get(), -1);
            if (!logits) {
                throw std::runtime_error("no next-token logits");
            }
            std::cout << "LOGITS " << llama_memory_seq_pos_max(memory, 0) + 1 << '\n';
            std::cout.write(reinterpret_cast<const char *>(logits), vocab_size * sizeof(float));
        } else {
            throw std::runtime_error("unknown worker command");
        }
        std::cout << std::flush;
    }
    return 0;
} catch (const std::exception & error) {
    std::cerr << "llama worker: " << error.what() << '\n';
    return 1;
}
