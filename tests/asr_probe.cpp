// ASR probe: transcribes audio files through the same entry points
// getFormattedASRCompletion() + completion() use: getASRPrompt ->
// getFormattedChatWithJinja -> completion with media_paths.
//
//   asr_probe <model.gguf> <mmproj.gguf> <audio> [audio...]
//             [--language xx] [--context text] [--reasoning none|auto] [--parallel] [--n-ctx N]
//
// --parallel runs the requests through the slot manager (parallel.completion()).
//
// Each audio file is transcribed in turn on the same context, so the second
// and later runs also exercise prompt/media cache reuse.

#include "rn-llama.h"
#include "rn-completion.h"
#include "chat.h"
#include "rn-slot-manager.h"
#include "rn-slot.h"

#include <chrono>
#include <thread>
#include <cstdio>
#include <string>
#include <vector>

using namespace rnllama;

int main(int argc, char ** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s <model> <mmproj> <audio> [audio...] [--language xx] [--context text] [--reasoning none|auto]\n", argv[0]);
        return 1;
    }
    const std::string model_path = argv[1];
    const std::string mmproj_path = argv[2];
    std::vector<std::string> audios;
    std::string language, context_text, reasoning = "auto";
    bool parallel = false;
    int n_ctx = 4096;
    for (int i = 3; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "--language" && i + 1 < argc) language = argv[++i];
        else if (a == "--context" && i + 1 < argc) context_text = argv[++i];
        else if (a == "--reasoning" && i + 1 < argc) reasoning = argv[++i];
        else if (a == "--parallel") parallel = true;
        else if (a == "--n-ctx" && i + 1 < argc) n_ctx = std::stoi(argv[++i]);
        else audios.push_back(a);
    }

    llama_rn_context ctx;
    common_params params;
    params.model.path = model_path;
    params.n_ctx = n_ctx;
    params.n_batch = 512;
    params.cpuparams.n_threads = 8;
    params.n_gpu_layers = 0;
    if (!ctx.loadModel(params)) {
        std::fprintf(stderr, "loadModel failed\n");
        return 2;
    }
    if (!ctx.initMultimodal(mmproj_path, false)) {
        std::fprintf(stderr, "initMultimodal failed\n");
        return 3;
    }
    const auto cap = ctx.getASRCapabilities();
    // getFormattedChat() in JS formats with jinja only when this is true
    std::printf("[asr] max_segment_seconds=%d jinja_default=%d\n", cap.max_segment_seconds, (int) ctx.validateModelChatTemplate(true, nullptr));
    if (parallel) ctx.enableParallelMode(1, 512);

    for (const auto & audio : audios) {
        const auto asr = ctx.getASRPrompt(audio, language, context_text);

        json content = json::array();
        const json marker = {{"type", "text"}, {"text", "<__media__>"}};
        if (asr.media_first) content.push_back(marker);
        if (!asr.user.empty()) content.push_back({{"type", "text"}, {"text", asr.user}});
        if (!asr.media_first) content.push_back(marker);
        json messages = json::array();
        if (!asr.system.empty()) messages.push_back({{"role", "system"}, {"content", asr.system}});
        messages.push_back({{"role", "user"}, {"content", content}});

        const auto chat = ctx.getFormattedChatWithJinja(messages.dump(), "", "", "", false, "", true, reasoning);
        const std::string prompt = chat.prompt.str();
        std::printf("[asr] %s\n[asr] prompt: %s\n", audio.c_str(), prompt.c_str());

        if (parallel) {
            common_params rp = ctx.params;
            rp.prompt = prompt;
            rp.n_predict = 256;
            rp.sampling.temp = 0.0f;
            std::string content, reasoning_out, error;
            bool done = false;
            try {
                const auto tok = ctx.tokenize(prompt, {audio});
                ctx.slot_manager->queue_request(
                    rp, tok.tokens, {audio}, prompt, (int) chat.format, common_reasoning_format_from_name(reasoning),
                    chat.generation_prompt, chat.parser.empty() ? "" : chat.parser.save(), "", "", "", "", -1, -1,
                    [](const completion_token_output &) {},
                    [&](llama_rn_slot * slot) {
                        const auto out = slot->parseChatOutput(false);
                        content = out.content;
                        reasoning_out = out.reasoning_content;
                        error = slot->error_message;
                        done = true;
                    });
                for (int it = 0; it < 2000 && !done; it++) {
                    ctx.slot_manager->update_slots();
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
            } catch (const std::exception & e) {
                error = e.what();
            }
            std::printf("[asr] parallel done=%d error=%s\n", (int) done, error.c_str());
            std::printf("[asr] content  : %s\n", content.c_str());
            std::printf("[asr] reasoning: %s\n", reasoning_out.c_str());
            continue;
        }

        ctx.completion->rewind();
        ctx.params.prompt = prompt;
        ctx.params.n_predict = 256;
        ctx.params.sampling.temp = 0.0f;
        if (!ctx.completion->initSampling()) {
            std::fprintf(stderr, "initSampling failed\n");
            return 4;
        }
        const auto t0 = std::chrono::steady_clock::now();
        try {
            ctx.completion->beginCompletion((int) chat.format, common_reasoning_format_from_name(reasoning),
                                            chat.generation_prompt, chat.parser.empty() ? "" : chat.parser.save());
            ctx.completion->loadPrompt({audio});
            while (ctx.completion->has_next_token) (void) ctx.completion->doCompletion();
        } catch (const std::exception & e) {
            std::fprintf(stderr, "[asr] completion failed: %s\n", e.what());
            ctx.completion->endCompletion();
            continue;
        }
        ctx.completion->endCompletion();
        const auto t1 = std::chrono::steady_clock::now();
        const auto out = ctx.completion->parseChatOutput(false);
        std::printf("[asr] raw      : %s\n", ctx.completion->generated_text.c_str());
        std::printf("[asr] content  : %s\n", out.content.c_str());
        std::printf("[asr] reasoning: %s\n", out.reasoning_content.c_str());
        std::printf("[asr] tokens=%zu time=%.2fs\n", ctx.completion->num_tokens_predicted,
                    std::chrono::duration<double>(t1 - t0).count());
    }
    return 0;
}
