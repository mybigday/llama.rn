// ASR probe: transcribes audio files through the same entry points the JS
// layer uses (getFormattedChatWithJinja -> completion with media_paths), with
// the prompt built from llama.cpp's common_chat_get_asr_prompt() the way the
// server's /v1/audio/transcriptions does (tools/server/server-chat.cpp).
//
//   asr_probe <model.gguf> <mmproj.gguf> <audio> [audio...]
//             [--language xx] [--context text] [--reasoning none|auto]
//
// Each audio file is transcribed in turn on the same context, so the second
// and later runs also exercise prompt/media cache reuse.

#include "rn-llama.h"
#include "rn-completion.h"
#include "chat.h"
#include "tools/mtmd/mtmd-helper.h"

#include <chrono>
#include <cstdio>
#include <fstream>
#include <iterator>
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
    for (int i = 3; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "--language" && i + 1 < argc) language = argv[++i];
        else if (a == "--context" && i + 1 < argc) context_text = argv[++i];
        else if (a == "--reasoning" && i + 1 < argc) reasoning = argv[++i];
        else audios.push_back(a);
    }

    llama_rn_context ctx;
    common_params params;
    params.model.path = model_path;
    params.n_ctx = 4096;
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
    std::printf("[asr] enc_dec=%d audio=%d\n",
                (int) (llama_model_has_encoder(ctx.model) && llama_model_has_decoder(ctx.model)),
                (int) ctx.isMultimodalSupportAudio());

    for (const auto & audio : audios) {
        common_chat_prompt_preset preset = common_chat_get_asr_prompt(ctx.templates.get(), language, 0.0, context_text);
        if (preset.needs_audio_length) {
            std::ifstream f(audio, std::ios::binary);
            const std::string buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            mtmd_helper_media_meta meta;
            if (mtmd_helper_get_media_meta((const unsigned char *) buf.data(), buf.size(), mtmd_helper_init_opt_default(), &meta) == 0) {
                preset = common_chat_get_asr_prompt(ctx.templates.get(), language, meta.duration, context_text);
            }
        }
        std::string user = context_text;
        if (user.empty() || preset.has_context) user = preset.user;
        if (!language.empty() && !preset.has_language) user += " (language: " + language + ")";

        json content = json::array();
        const json marker = {{"type", "text"}, {"text", "<__media__>"}};
        if (preset.media_first) content.push_back(marker);
        if (!user.empty()) content.push_back({{"type", "text"}, {"text", user}});
        if (!preset.media_first) content.push_back(marker);
        json messages = json::array();
        if (!preset.system.empty()) messages.push_back({{"role", "system"}, {"content", preset.system}});
        messages.push_back({{"role", "user"}, {"content", content}});

        const auto chat = ctx.getFormattedChatWithJinja(messages.dump(), "", "", "", false, "", true, reasoning);
        const std::string prompt = chat.prompt.str();
        std::printf("[asr] %s\n[asr] prompt: %s\n", audio.c_str(), prompt.c_str());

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
