// Optional, standalone llama.cpp reference for "bench model" with identical
// deterministic input IDs. No dependency on llama.cpp in DumbRunner itself.
#include <llama.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 2) return 1;
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    auto* model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 2;
    auto cp = llama_context_default_params();
    cp.n_ctx = 16384;
    cp.n_threads = cp.n_threads_batch = 4;
    cp.n_batch = cp.n_ubatch = 256;
    auto* ctx = llama_init_from_model(model, cp);
    if (!ctx) return 3;
    using Clock = std::chrono::steady_clock;
    constexpr int prompt = 256, decode = 32;
    std::vector<llama_token> ids(prompt + decode);
    int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    for (int i = 0; i < prompt + decode; ++i) ids[i] = (42 + i * 17) % vocab;
    auto* batch = llama_batch_ext_init(ctx);
    if (!batch) return 4;
    auto step = [&](int offset, int n) {
        llama_batch_ext_clear(batch);
        for (int i = 0; i < n; ++i) {
            llama_pos pos = offset + i;
            int index = llama_batch_ext_add_token(batch, 0, ids[pos]);
            if (index < 0 || !llama_batch_ext_set_pos(batch, index, &pos) ||
                !llama_batch_ext_set_output_logits(batch, index, i == n - 1)) return false;
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) return false;
        llama_synchronize(ctx);
        return true;
    };
    std::vector<double> pre, dec;
    for (int r = -1; r < 3; ++r) {
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_synchronize(ctx);
        auto start = Clock::now();
        if (!step(0, prompt)) return 4;
        auto first = Clock::now();
        for (int i = 0; i < decode; ++i)
            if (!step(prompt + i, 1)) return 5;
        auto end = Clock::now();
        if (r >= 0) {
            pre.push_back(std::chrono::duration<double>(first - start).count());
            dec.push_back(std::chrono::duration<double>(end - first).count());
        }
    }
    std::sort(pre.begin(), pre.end());
    std::sort(dec.begin(), dec.end());
    std::printf("{\"prefill_tps\":%.3f,\"decode_tps\":%.3f,\"ttft_ms\":%.3f}\n",
                prompt / pre[1], decode / dec[1], pre[1] * 1000);
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
