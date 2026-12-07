#include "llama.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using Clock = std::chrono::steady_clock;

double ms(Clock::time_point start, Clock::time_point finish = Clock::now()) {
    return std::chrono::duration<double, std::milli>(finish - start).count();
}

int positive_int(std::string_view value, int maximum) {
    int result = 0;
    const auto end = value.data() + value.size();
    const auto parsed = std::from_chars(value.data(), end, result);
    if (parsed.ec != std::errc{} || parsed.ptr != end || result < 1 || result > maximum) {
        throw std::runtime_error("invalid numeric argument: " + std::string(value));
    }
    return result;
}

struct Backend {
    Backend() { llama_backend_init(); }
    ~Backend() { llama_backend_free(); }
};

int main(int argc, char** argv) try {
    if (argc != 6) {
        std::cerr << "Usage: edge-cli MODEL THREADS CONTEXT NEW_TOKENS PROMPT\n";
        return 1;
    }
    const int threads = positive_int(argv[2], 256);
    const int context_size = positive_int(argv[3], 32768);
    const int new_tokens = positive_int(argv[4], context_size);
    const std::string prompt = argv[5];

    const auto start = Clock::now();
    const Backend backend;
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1], mp), llama_model_free);
    if (!model) {
        throw std::runtime_error("could not load model");
    }
    const double load_ms = ms(start);

    const llama_vocab* vocab = llama_model_get_vocab(model.get());
    const int capacity = -llama_tokenize(vocab, prompt.data(), prompt.size(), nullptr, 0, true, false);
    if (capacity <= 0 || capacity > context_size - new_tokens) {
        throw std::runtime_error("prompt and output budget do not fit this context");
    }
    std::vector<llama_token> tokens(capacity);
    const int prompt_tokens = llama_tokenize(vocab, prompt.data(), prompt.size(),
        tokens.data(), capacity, true, false);
    if (prompt_tokens <= 0) {
        throw std::runtime_error("tokenization failed");
    }

    constexpr int batch_size = 512;
    auto cp = llama_context_default_params();
    cp.n_ctx = context_size;
    cp.n_batch = batch_size;
    cp.n_threads = threads;
    cp.n_threads_batch = threads;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
        llama_init_from_model(model.get(), cp), llama_free);
    std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> sampler(
        llama_sampler_init_greedy(), llama_sampler_free);
    if (!ctx || !sampler) {
        throw std::runtime_error("failed to initialize context or sampler");
    }

    const auto prefill_start = Clock::now();
    for (int offset = 0; offset < prompt_tokens; offset += batch_size) {
        auto batch = llama_batch_get_one(tokens.data() + offset, std::min(batch_size, prompt_tokens - offset));
        if (llama_decode(ctx.get(), batch) != 0) {
            throw std::runtime_error("prefill failed");
        }
    }
    llama_synchronize(ctx.get());
    const double prefill_ms = ms(prefill_start);

    std::string generated;
    int emitted = 0;
    Clock::time_point first_token, last_token;
    for (; emitted < new_tokens; ++emitted) {
        llama_token token = llama_sampler_sample(sampler.get(), ctx.get(), -1);
        if (llama_vocab_is_eog(vocab, token)) {
            break;
        }
        last_token = Clock::now();
        if (emitted == 0) {
            first_token = last_token;
        }
        char piece[128];
        const int bytes = llama_token_to_piece(vocab, token, piece, sizeof(piece), 0, false);
        if (bytes < 0) {
            throw std::runtime_error("token piece exceeds the output buffer");
        }
        generated.append(piece, bytes);
        if (emitted + 1 < new_tokens && llama_decode(ctx.get(), llama_batch_get_one(&token, 1)) != 0) {
            throw std::runtime_error("decode failed");
        }
    }
    std::cout << generated << '\n';
    const double decode_ms = emitted > 1 ? ms(first_token, last_token) : 0.0;
    std::cerr << std::fixed << std::setprecision(3)
        << "METRICS {\"prompt_tokens\":" << prompt_tokens
        << ",\"output_tokens\":" << emitted
        << ",\"load_ms\":" << load_ms
        << ",\"prefill_ms\":" << prefill_ms
        << ",\"first_token_ms\":" << (emitted ? std::to_string(ms(prefill_start, first_token)) : "null")
        << ",\"start_to_first_token_ms\":" << (emitted ? std::to_string(ms(start, first_token)) : "null")
        << ",\"decode_tok_s\":" << (decode_ms > 0 ? (emitted - 1) * 1000.0 / decode_ms : 0.0)
        << "}\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
}
