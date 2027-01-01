#include <iostream>
#include <cassert>
#include <cmath>
#include <filesystem>
#include <vector>
#include <string>

// Include rnllama headers
#include "rn-llama.h"
#include "rn-completion.h"
#include "rn-tts.h"
#include "common.h"
#include "chat.h"
#include "sampling.h"

using namespace rnllama;

// Test result tracking
struct TestResults {
    int total_tests = 0;
    int passed_tests = 0;

    void run_test(const std::string& name, bool result) {
        total_tests++;
        std::cout << "TEST: " << name << " ... ";
        if (result) {
            std::cout << "PASSED" << std::endl;
            passed_tests++;
        } else {
            std::cout << "FAILED" << std::endl;
        }
    }

    void print_summary() {
        std::cout << "\n=== Test Summary ===" << std::endl;
        std::cout << "Total tests: " << total_tests << std::endl;
        std::cout << "Passed: " << passed_tests << std::endl;
        std::cout << "Failed: " << (total_tests - passed_tests) << std::endl;
        std::cout << "Success rate: " << (100.0 * passed_tests / total_tests) << "%" << std::endl;
    }
};

// Test basic context creation and model loading
bool test_context_creation_and_model_loading() {
    try {
        llama_rn_context ctx;

        // Setup basic parameters for the tiny model
        common_params params;

        // Get the path to our test model (relative to build directory)
        std::string model_path = "../tiny-random-llama.gguf";
        if (!std::filesystem::exists(model_path)) {
            std::cout << "Test model not found at: " << model_path << std::endl;
            return false;
        }

        params.model.path = model_path;
        params.n_ctx = 512; // Small context for testing
        params.n_batch = 128;
        params.cpuparams.n_threads = 1;
        params.n_gpu_layers = 0; // CPU only for tests
        params.no_kv_offload = true; // Force CPU-only mode // CPU only for tests
        params.no_kv_offload = true; // Force CPU-only mode

        // Try to load the model
        bool load_result = ctx.loadModel(params);

        if (!load_result) {
            std::cout << "Failed to load model" << std::endl;
            return false;
        }

        // Check that model was loaded
        if (ctx.model == nullptr) {
            std::cout << "Model is null after loading" << std::endl;
            return false;
        }

        // Check that context was created
        if (ctx.ctx == nullptr) {
            std::cout << "Context is null after loading" << std::endl;
            return false;
        }

        return true;
    } catch (const std::exception& e) {
        std::cout << "Exception: " << e.what() << std::endl;
        return false;
    } catch (...) {
        std::cout << "Unknown exception" << std::endl;
        return false;
    }
}

// Test tokenization functionality
bool test_tokenization() {
    try {
        llama_rn_context ctx;

        // Setup parameters
        common_params params;
        params.model.path = "../tiny-random-llama.gguf";
        params.n_ctx = 512;
        params.n_batch = 128;
        params.cpuparams.n_threads = 1;
        params.n_gpu_layers = 0; // CPU only for tests
        params.no_kv_offload = true; // Force CPU-only mode

        if (!ctx.loadModel(params)) {
            return false;
        }

        // Test tokenization with a simple string
        std::string test_text = "Hello, world!";
        std::vector<std::string> empty_media;

        llama_rn_tokenize_result result = ctx.tokenize(test_text, empty_media);

        // Should have some tokens
        if (result.tokens.empty()) {
            std::cout << "No tokens produced for test text" << std::endl;
            return false;
        }

        // Should not have media for text-only input
        if (result.has_media) {
            std::cout << "Unexpected media flag for text-only input" << std::endl;
            return false;
        }

        return true;
    } catch (const std::exception& e) {
        std::cout << "Exception: " << e.what() << std::endl;
        return false;
    } catch (...) {
        std::cout << "Unknown exception" << std::endl;
        return false;
    }
}

// A response format grammar starts at the generation prompt: sampling has to
// skip that prompt (TOOL_CALLS) and the parser has to read the reply back,
// also when the template puts an empty thinking block there (Qwen3, SmolLM3).

static bool sampler_accepts_reply(llama_model * model, common_grammar_type type,
                                  const common_chat_params & chat, const std::string & reply) {
    common_params_sampling sampling;
    sampling.grammar.type = type;
    sampling.grammar.grammar = chat.grammar;
    sampling.generation_prompt = chat.generation_prompt;

    const llama_vocab * vocab = llama_model_get_vocab(model);
    common_sampler * sampler = nullptr;
    bool accepted = true;
    try {
        sampler = common_sampler_init(model, sampling);
        for (llama_token token : common_tokenize(vocab, reply, false, true)) {
            common_sampler_accept(sampler, token, true);
        }
        common_sampler_accept(sampler, llama_vocab_eos(vocab), true);
    } catch (const std::exception &) {
        accepted = false;
    }
    if (sampler != nullptr) {
        common_sampler_free(sampler);
    }
    return accepted;
}

bool test_response_format_grammar_follows_generation_prompt() {
    try {
        llama_rn_context ctx;

        common_params params;
        params.model.path = "../tiny-random-llama.gguf";
        params.n_ctx = 512;
        params.n_batch = 128;
        params.cpuparams.n_threads = 1;
        params.n_gpu_layers = 0;
        params.no_kv_offload = true;

        if (!ctx.loadModel(params)) {
            return false;
        }

        const std::string chat_template =
            "{%- for message in messages -%}"
            "<|im_start|>{{ message.role }}\n"
            "{%- if message.role == 'assistant' and message.reasoning_content -%}"
            "<think>\n{{ message.reasoning_content }}\n</think>\n\n"
            "{%- endif -%}"
            "{{ message.content }}<|im_end|>\n"
            "{%- endfor -%}"
            "{%- if add_generation_prompt -%}"
            "<|im_start|>assistant\n"
            "{%- if enable_thinking is defined and enable_thinking is false -%}<think>\n\n</think>\n\n{%- endif -%}"
            "{%- endif -%}";
        const std::string messages = R"([{"role":"user","content":"Give me an object"}])";
        const std::string json_schema =
            R"({"type":"object","properties":{"a":{"type":"string"}},"required":["a"]})";
        const std::string reply = R"({"a": "b"})";
        const std::string thinking_reply = "<think>\nhm\n</think>\n\n" + reply;

        for (const char * reasoning_format : {"none", "auto"}) {
            for (bool enable_thinking : {false, true}) {
                const std::string label = std::string("reasoning_format=") + reasoning_format +
                    ", enable_thinking=" + (enable_thinking ? "true" : "false");

                common_chat_params chat = ctx.getFormattedChatWithJinja(
                    messages, chat_template, json_schema, "", false, "", enable_thinking, reasoning_format);
                if (chat.grammar.empty() || chat.grammar_lazy || chat.generation_prompt.empty()) {
                    std::cout << label << ": expected a non-lazy grammar and a generation prompt" << std::endl;
                    return false;
                }

                if (!sampler_accepts_reply(ctx.model, COMMON_GRAMMAR_TYPE_TOOL_CALLS, chat, reply)) {
                    std::cout << label << ": grammar rejects the reply" << std::endl;
                    return false;
                }
                if (sampler_accepts_reply(ctx.model, COMMON_GRAMMAR_TYPE_USER, chat, reply)) {
                    std::cout << label << ": a grammar that is not skipped takes the reply too" << std::endl;
                    return false;
                }

                // 'none' only turns into 'auto' when the prompt has a thinking block
                const bool expect_thinking = std::string(reasoning_format) == "auto" || !enable_thinking;
                if (sampler_accepts_reply(ctx.model, COMMON_GRAMMAR_TYPE_TOOL_CALLS, chat, thinking_reply) !=
                    (expect_thinking && enable_thinking)) {
                    std::cout << label << ": unexpected handling of a thinking reply" << std::endl;
                    return false;
                }

                llama_rn_context_completion completion(nullptr);
                completion.current_chat_format = (int) chat.format;
                completion.current_chat_parser = chat.parser.save();
                completion.current_generation_prompt = chat.generation_prompt;
                completion.generated_text = reply;
                const completion_chat_output output = completion.parseChatOutput(false);
                if (output.content != reply) {
                    std::cout << label << ": content is '" << output.content << "'" << std::endl;
                    return false;
                }
            }
        }

        return true;
    } catch (const std::exception& e) {
        std::cout << "Exception: " << e.what() << std::endl;
        return false;
    } catch (...) {
        std::cout << "Unknown exception" << std::endl;
        return false;
    }
}

// Test completion functionality
bool test_completion() {
    try {
        llama_rn_context ctx;

        // Setup parameters
        common_params params;
        params.model.path = "../tiny-random-llama.gguf";
        params.n_ctx = 512;
        params.n_batch = 128;
        params.cpuparams.n_threads = 1;
        params.n_gpu_layers = 0; // CPU only for tests
        params.no_kv_offload = true; // Force CPU-only mode
        params.n_predict = -1;

        if (!ctx.loadModel(params)) {
            std::cout << "Failed to load model for completion test" << std::endl;
            return false;
        }

        // Create completion context
        if (ctx.completion == nullptr) {
            ctx.completion = new llama_rn_context_completion(&ctx);
        }

        // Initialize sampling
        if (!ctx.completion->initSampling()) {
            std::cout << "Failed to initialize sampling" << std::endl;
            return false;
        }

        // Test prompt loading
        std::string test_prompt = "Hello";
        std::vector<std::string> empty_media;

        // Set the prompt in params for loadPrompt to use
        ctx.params.prompt = test_prompt;

        // Load the prompt
        ctx.completion->loadPrompt(empty_media);

        // Test completion setup
        ctx.completion->beginCompletion();

        // Check that completion was initialized properly
        if (!ctx.completion->is_predicting) {
            std::cout << "Completion not in predicting state" << std::endl;
            return false;
        }

        // Test token generation
        int tokens_generated = 0;
        std::string generated_text = "";
        while (ctx.completion->has_next_token && tokens_generated < 10) { // Generate only a few tokens
            completion_token_output token_output = ctx.completion->nextToken();

            // Check that we got a valid token
            if (token_output.tok == -1) {
                std::cout << "Generated invalid token" << std::endl;
                break;
            }

            // Convert token to text and add to generated string
            std::string token_str = tokens_to_output_formatted_string(ctx.ctx, token_output.tok);
            generated_text += token_str;

            tokens_generated++;

            // Check if we should stop
            if (ctx.completion->stopped_eos || ctx.completion->stopped_limit ||
                ctx.completion->stopped_word || ctx.completion->is_interrupted) {
                break;
            }
        }

        // Print the generated text
        std::cout << "Generated text: \"" << generated_text << "\"" << std::endl;

        // Test interruption
        ctx.completion->is_interrupted = true;

        // End completion
        ctx.completion->endCompletion();

        // Verify state after completion
        if (ctx.completion->is_predicting) {
            std::cout << "Completion still in predicting state after end" << std::endl;
            return false;
        }

        // Check that we generated some tokens (even if just 1)
        if (tokens_generated == 0) {
            std::cout << "No tokens were generated" << std::endl;
            return false;
        }

        return true;
    } catch (const std::exception& e) {
        std::cout << "Exception: " << e.what() << std::endl;
        return false;
    } catch (...) {
        std::cout << "Unknown exception" << std::endl;
        return false;
    }
}

// Shared helper: run one classic (non-parallel) completion of up to `max_tokens`
// tokens through the same rewind -> loadPrompt -> beginCompletion -> doCompletion
// -> endCompletion sequence the JSI completion() binding uses.
static int run_classic_completion(llama_rn_context& ctx, const std::string& prompt, int max_tokens,
                                  std::vector<llama_token>* tokens = nullptr) {
    std::vector<std::string> empty_media;
    ctx.completion->rewind();
    if (!ctx.completion->initSampling()) {
        return -1;
    }
    ctx.params.prompt = prompt;
    ctx.completion->loadPrompt(empty_media);
    ctx.completion->beginCompletion();

    int generated = 0;
    while (ctx.completion->has_next_token && generated < max_tokens) {
        completion_token_output out = ctx.completion->doCompletion();
        if (out.tok == -1) break;
        if (tokens) tokens->push_back(out.tok);
        generated++;
    }
    ctx.completion->is_interrupted = true;
    ctx.completion->endCompletion();
    return generated;
}

static bool setup_completion_context(llama_rn_context& ctx) {
    common_params params;
    params.model.path = "../tiny-random-llama.gguf";
    params.n_ctx = 512;
    params.n_batch = 128;
    params.cpuparams.n_threads = 1;
    params.n_gpu_layers = 0;
    params.no_kv_offload = true;
    params.n_predict = -1;
    if (!ctx.loadModel(params)) {
        std::cout << "Failed to load model" << std::endl;
        return false;
    }
    if (ctx.completion == nullptr) {
        ctx.completion = new llama_rn_context_completion(&ctx);
    }
    return true;
}

// Regression test for #401 (2): generated_token_probs must be reset by rewind(),
// otherwise completion_probabilities accumulates across completion() calls.
bool test_completion_probabilities_reset_between_completions() {
    try {
        llama_rn_context ctx;
        if (!setup_completion_context(ctx)) return false;

        ctx.params.sampling.n_probs = 3;

        const int first = run_classic_completion(ctx, "Hello", 4);
        if (first <= 0) {
            std::cout << "First completion generated no tokens" << std::endl;
            return false;
        }
        const size_t first_probs = ctx.completion->generated_token_probs.size();
        if (first_probs != (size_t) first) {
            std::cout << "First completion: expected " << first << " prob entries, got " << first_probs << std::endl;
            return false;
        }

        const int second = run_classic_completion(ctx, "World", 4);
        if (second <= 0) {
            std::cout << "Second completion generated no tokens" << std::endl;
            return false;
        }
        const size_t second_probs = ctx.completion->generated_token_probs.size();
        if (second_probs != (size_t) second) {
            std::cout << "Second completion: expected " << second << " prob entries, got " << second_probs
                      << " (stale entries from the first completion leaked)" << std::endl;
            return false;
        }

        for (const auto& entry : ctx.completion->generated_token_probs) {
            if (entry.probs.empty() || entry.probs.size() > 3) {
                std::cout << "Unexpected probs size " << entry.probs.size() << std::endl;
                return false;
            }
        }
        return true;
    } catch (const std::exception& e) {
        std::cout << "Exception: " << e.what() << std::endl;
        return false;
    } catch (...) {
        std::cout << "Unknown exception" << std::endl;
        return false;
    }
}

// #401 (3): post_sampling_probs=false must report a raw softmax over the logits
// even when the sampler chain truncates candidates (top_k = 1 here), while the
// default post-sampling mode reflects that truncation.
bool test_n_probs_post_sampling_vs_raw() {
    try {
        llama_rn_context ctx;
        if (!setup_completion_context(ctx)) return false;

        ctx.params.sampling.n_probs = 4;
        ctx.params.sampling.top_k = 1;
        ctx.params.sampling.temp = 1.0f;

        // Post-sampling: top_k = 1 leaves a single candidate with p == 1
        ctx.post_sampling_probs = true;
        if (run_classic_completion(ctx, "Hello", 2) <= 0) return false;
        for (const auto& entry : ctx.completion->generated_token_probs) {
            if (entry.probs.size() != 1 || std::fabs(entry.probs[0].prob - 1.0f) > 1e-4f) {
                std::cout << "post-sampling: expected 1 candidate with p=1, got "
                          << entry.probs.size() << " (p0=" << (entry.probs.empty() ? -1.f : entry.probs[0].prob) << ")" << std::endl;
                return false;
            }
        }

        // Raw: full top-4 softmax, sorted descending, sum < 1 over a large vocab
        ctx.post_sampling_probs = false;
        if (run_classic_completion(ctx, "Hello", 2) <= 0) return false;
        for (const auto& entry : ctx.completion->generated_token_probs) {
            if (entry.probs.size() != 4) {
                std::cout << "raw: expected 4 entries, got " << entry.probs.size() << std::endl;
                return false;
            }
            float sum = 0.0f;
            for (size_t i = 0; i < entry.probs.size(); ++i) {
                const float p = entry.probs[i].prob;
                if (p <= 0.0f || p > 1.0f || (i > 0 && p > entry.probs[i - 1].prob)) {
                    std::cout << "raw: bad ordering / range at " << i << std::endl;
                    return false;
                }
                sum += p;
            }
            if (sum > 1.0f + 1e-4f) {
                std::cout << "raw: top-4 probabilities sum to " << sum << std::endl;
                return false;
            }
            // The greedy pick (top_k = 1) must be the raw argmax as well
            if (entry.probs[0].tok != entry.tok) {
                std::cout << "raw: argmax " << entry.probs[0].tok << " != sampled " << entry.tok << std::endl;
                return false;
            }
        }
        ctx.params.sampling.top_k = 40;
        return true;
    } catch (const std::exception& e) {
        std::cout << "Exception: " << e.what() << std::endl;
        return false;
    } catch (...) {
        std::cout << "Unknown exception" << std::endl;
        return false;
    }
}

// Regression test for #401 (1): logit_bias is a std::vector<llama_logit_bias> and
// must be populated with push_back (indexing an empty vector is an OOB write).
// A huge positive bias on one token must make the sampler pick it every time.
bool test_logit_bias_forces_token() {
    try {
        llama_rn_context ctx;
        if (!setup_completion_context(ctx)) return false;

        const llama_vocab * vocab = llama_model_get_vocab(ctx.model);
        const llama_token eos = llama_vocab_eos(vocab);
        // Pick a regular token that is not EOS so generation keeps going.
        llama_token forced = 5;
        if (forced == eos) forced = 6;

        ctx.params.sampling.logit_bias.clear();
        ctx.params.sampling.logit_bias.push_back({ forced, 1000.0f });
        ctx.params.sampling.logit_bias.push_back({ eos, -INFINITY });

        std::vector<std::string> empty_media;
        ctx.completion->rewind();
        if (!ctx.completion->initSampling()) return false;
        ctx.params.prompt = "Hello";
        ctx.completion->loadPrompt(empty_media);
        ctx.completion->beginCompletion();

        int generated = 0;
        while (ctx.completion->has_next_token && generated < 4) {
            completion_token_output out = ctx.completion->doCompletion();
            if (out.tok == -1) break;
            if (out.tok != forced) {
                std::cout << "Expected biased token " << forced << ", got " << out.tok << std::endl;
                ctx.completion->is_interrupted = true;
                ctx.completion->endCompletion();
                return false;
            }
            generated++;
        }
        ctx.completion->is_interrupted = true;
        ctx.completion->endCompletion();
        ctx.params.sampling.logit_bias.clear();
        return generated == 4;
    } catch (const std::exception& e) {
        std::cout << "Exception: " << e.what() << std::endl;
        return false;
    } catch (...) {
        std::cout << "Unknown exception" << std::endl;
        return false;
    }
}

// The dynamic temperature range changes the candidate probabilities, and a range
// of 0 leaves them as the plain temperature does.
bool test_dynamic_temperature() {
    try {
        llama_rn_context ctx;
        if (!setup_completion_context(ctx)) return false;

        auto & sparams = ctx.params.sampling;
        sparams.n_probs = 4;
        sparams.top_k = 4;
        sparams.temp = 1.0f;
        ctx.post_sampling_probs = true;

        auto top_prob = [&](float range, float exponent) {
            sparams.dynatemp_range = range;
            sparams.dynatemp_exponent = exponent;
            if (run_classic_completion(ctx, "Hello", 1) != 1) return -1.0f;
            const auto & probs = ctx.completion->generated_token_probs;
            return probs.empty() || probs[0].probs.empty() ? -1.0f : probs[0].probs[0].prob;
        };

        const float plain = top_prob(0.0f, 1.0f);
        const float dynamic = top_prob(0.9f, 1.0f);
        const float exponent = top_prob(0.9f, 8.0f);
        const float again = top_prob(0.0f, 1.0f);
        std::cout << "(plain=" << plain << " dynamic=" << dynamic << " exponent=" << exponent << ") ";
        return plain > 0.0f && dynamic > 0.0f && exponent > 0.0f && dynamic != plain && exponent != dynamic && again == plain;
    } catch (const std::exception& e) {
        std::cout << "Exception: " << e.what() << std::endl;
        return false;
    }
}

// n_min_predict holds the end of generation back for its first n tokens.
bool test_n_min_predict_holds_back_eos() {
    try {
        llama_rn_context ctx;
        if (!setup_completion_context(ctx)) return false;

        const llama_token eos = llama_vocab_eos(llama_model_get_vocab(ctx.model));
        ctx.params.sampling.logit_bias.clear();
        ctx.params.sampling.logit_bias.push_back({ eos, 1000.0f });

        ctx.n_min_predict = -1;
        const int without = run_classic_completion(ctx, "Hello", 20);
        ctx.n_min_predict = 5;
        const int with = run_classic_completion(ctx, "Hello", 20);
        ctx.n_min_predict = -1;
        ctx.params.sampling.logit_bias.clear();
        if (without != 0 || with != 5) {
            std::cout << "Expected 0 and 5 tokens, got " << without << " and " << with << std::endl;
            return false;
        }
        return true;
    } catch (const std::exception& e) {
        std::cout << "Exception: " << e.what() << std::endl;
        return false;
    }
}

// Test that partial init failures return false instead of dereferencing a null context.
bool test_context_init_failure_is_graceful() {
    try {
        llama_rn_context ctx;

        common_params params;
        params.model.path = "../tiny-random-llama.gguf";
        params.n_ctx = 512;
        params.n_batch = 0;
        params.n_ubatch = 0;
        params.cpuparams.n_threads = 1;
        params.n_gpu_layers = 0;
        params.no_kv_offload = true;

        bool load_result = ctx.loadModel(params);

        if (load_result) {
            std::cout << "Expected loadModel to fail when n_batch and n_ubatch are zero" << std::endl;
            return false;
        }

        if (ctx.model == nullptr) {
            std::cout << "Expected model to load before context creation failed" << std::endl;
            return false;
        }

        if (ctx.ctx != nullptr) {
            std::cout << "Context should remain null after failed initialization" << std::endl;
            return false;
        }

        if (ctx.n_ctx != 0) {
            std::cout << "n_ctx should remain unset after failed initialization" << std::endl;
            return false;
        }

        return true;
    } catch (const std::exception& e) {
        std::cout << "Exception: " << e.what() << std::endl;
        return false;
    } catch (...) {
        std::cout << "Unknown exception" << std::endl;
        return false;
    }
}

// Test utility functions
bool test_utilities() {
    try {
        // Test kv_cache_type_from_str function
        ggml_type cache_type = kv_cache_type_from_str("f16");
        // Just ensure it doesn't crash and returns some valid value

        // Test flash attention type parsing
        enum llama_flash_attn_type flash_type = flash_attn_type_from_str("auto");
        // Just ensure it doesn't crash

        return true;
    } catch (const std::exception& e) {
        std::cout << "Exception: " << e.what() << std::endl;
        return false;
    } catch (...) {
        std::cout << "Unknown exception" << std::endl;
        return false;
    }
}

bool test_completion_generation_timing() {
    try {
        llama_rn_context_completion completion(nullptr);

        completion.startGenerationTiming();
        completion.t_start_generation = ggml_time_us() - 1000;
        completion.num_tokens_predicted = 3;
        completion.updateGenerationTiming();

        if (completion.t_token_generation <= 0.0) {
            std::cout << "Generation timing was not populated" << std::endl;
            return false;
        }

        completion.resetGenerationTimings();
        return completion.t_start_generation == 0 &&
               completion.t_token_generation == 0.0;
    } catch (const std::exception& e) {
        std::cout << "Exception: " << e.what() << std::endl;
        return false;
    } catch (...) {
        std::cout << "Unknown exception" << std::endl;
        return false;
    }
}

// draft-simple: a standalone draft model must actually be loaded and used by the
// direct completion path (draft_tokens stayed 0 before it was wired up).
static bool setup_draft_simple_context(llama_rn_context& ctx, const std::string& model_path) {
    common_params params;
    params.model.path = model_path;
    params.n_ctx = 512;
    params.n_batch = 128;
    params.cpuparams.n_threads = 1;
    params.n_gpu_layers = 0;
    params.no_kv_offload = true;
    params.n_predict = -1;
    params.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE };
    params.speculative.draft.mparams.path = model_path; // identical draft
    params.speculative.draft.n_max = 3;
    params.speculative.draft.n_gpu_layers = 0;
    if (!ctx.loadModel(params)) {
        std::cout << "Failed to load model" << std::endl;
        return false;
    }
    if (ctx.completion == nullptr) {
        ctx.completion = new llama_rn_context_completion(&ctx);
    }
    return true;
}

bool test_draft_simple_completion() {
    try {
        llama_rn_context ctx;
        if (!setup_draft_simple_context(ctx, "../tiny-random-llama.gguf")) return false;
        if (ctx.draft_model == nullptr) {
            std::cout << "Draft model was not loaded" << std::endl;
            return false;
        }

        // Greedy target + identical draft: every draft should be accepted.
        ctx.params.sampling.temp = 0.0f;

        const int generated = run_classic_completion(ctx, "Hello", 8);
        std::cout << "[generated " << generated << ", drafted " << ctx.completion->num_draft_tokens
                  << ", accepted " << ctx.completion->num_draft_tokens_accepted << "] ";
        return generated > 0 && ctx.completion->num_draft_tokens > 0 &&
               ctx.completion->num_draft_tokens_accepted > 0;
    } catch (const std::exception& e) {
        std::cout << "Exception: " << e.what() << std::endl;
        return false;
    }
}

// draft-simple cannot roll back recurrent/hybrid memory (no rs sequences), so it must
// fail with an error instead of aborting in seq_rm on the first rejected draft.
bool test_draft_simple_rejects_hybrid() {
    const std::string hybrid_path = "../models/lfm2.gguf";
    if (!std::filesystem::exists(hybrid_path)) {
        std::cout << "[SKIP: run tests/models/download.sh for lfm2] ";
        return true;
    }
    try {
        llama_rn_context ctx;
        if (!setup_draft_simple_context(ctx, hybrid_path)) return false;
        run_classic_completion(ctx, "Hello", 4);
        std::cout << "Expected an exception" << std::endl;
        return false;
    } catch (const std::exception& e) {
        return std::string(e.what()).find("recurrent or hybrid") != std::string::npos;
    }
}

// A speculative completion whose draft context can't be created fails before the
// prompt is decoded. On a fresh context the KV cache stays empty, so the next
// completion must not take the never-decoded prompt as a cached prefix.
bool test_draft_init_failure_keeps_cache_consistent() {
    try {
        const std::string prompt = "The quick brown fox jumps over the lazy dog. Once upon a time";

        llama_rn_context ref;
        if (!setup_completion_context(ref)) return false;
        ref.params.sampling.temp = 0.0f;
        std::vector<llama_token> expected;
        run_classic_completion(ref, prompt, 8, &expected);

        llama_rn_context ctx;
        if (!setup_draft_simple_context(ctx, "../tiny-random-llama.gguf")) return false;
        ctx.params.sampling.temp = 0.0f;
        // A quantized V cache needs flash attention, so the draft context init fails
        ctx.params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        ctx.params.speculative.draft.cache_type_v = GGML_TYPE_Q8_0;
        try {
            run_classic_completion(ctx, prompt, 8);
            std::cout << "Expected the draft context init to fail" << std::endl;
            return false;
        } catch (const std::exception& e) {
            if (std::string(e.what()) != "failed to create draft context") {
                std::cout << "Unexpected exception: " << e.what() << std::endl;
                return false;
            }
            // As the JSI completion task does on a throw
            ctx.completion->endCompletion();
        }

        ctx.params.speculative.types = { COMMON_SPECULATIVE_TYPE_NONE };
        std::vector<llama_token> got;
        run_classic_completion(ctx, prompt, 8, &got);
        return !expected.empty() && got == expected;
    } catch (const std::exception& e) {
        std::cout << "Exception: " << e.what() << std::endl;
        return false;
    }
}

// bench() right after a completion: the warm-up decodes from position 0, so the
// chat cache has to go first, together with the completion's record of it.
bool test_bench_after_completion() {
    try {
        const std::string turn1 = "The quick brown fox jumps over the lazy dog. ";
        const std::string turn2 = turn1 + "Then it ran into the forest and";

        llama_rn_context ref;
        if (!setup_completion_context(ref)) return false;
        ref.params.sampling.temp = 0.0f;
        std::vector<llama_token> expected;
        run_classic_completion(ref, turn2, 8, &expected);

        llama_rn_context ctx;
        if (!setup_completion_context(ctx)) return false;
        ctx.params.sampling.temp = 0.0f;
        // Also leaves is_interrupted set, as a stopped completion does.
        run_classic_completion(ctx, turn1, 8);

        const json result = ctx.completion->bench(32, 8, 1, 1);
        if (result.empty() || result["speed_pp"].get<double>() <= 0.0 ||
            result["speed_tg"].get<double>() <= 0.0) {
            std::cout << "bench: " << result.dump() << std::endl;
            return false;
        }

        // The next turn must not reuse the prefix the bench discarded.
        std::vector<llama_token> got;
        run_classic_completion(ctx, turn2, 8, &got);
        return !expected.empty() && got == expected;
    } catch (const std::exception& e) {
        std::cout << "Exception: " << e.what() << std::endl;
        return false;
    }
}

// Incomplete UTF-8 bytes at EOS, context_full, or repeated lead bytes past
// n_predict must not trap doCompletion() in an infinite loop, while a valid
// split multi-byte character at the n_predict boundary still gets extended.
bool test_incomplete_utf8_termination() {
    try {
        llama_rn_context ctx;
        if (!setup_completion_context(ctx)) return false;

        const llama_vocab * vocab = llama_model_get_vocab(ctx.model);
        const llama_token eos = llama_vocab_eos(vocab);
        const int32_t n_vocab = llama_vocab_n_tokens(vocab);

        llama_token tok_c3 = LLAMA_TOKEN_NULL;
        llama_token tok_a9 = LLAMA_TOKEN_NULL;
        for (llama_token t = 0; t < n_vocab; ++t) {
            if (llama_vocab_is_eog(vocab, t)) continue;
            const std::string piece = common_token_to_piece(ctx.ctx, t);
            if (piece == "\xC3") tok_c3 = t;
            if (piece == "\xA9") tok_a9 = t;
            if (tok_c3 != LLAMA_TOKEN_NULL && tok_a9 != LLAMA_TOKEN_NULL) break;
        }
        if (tok_c3 == LLAMA_TOKEN_NULL || tok_a9 == LLAMA_TOKEN_NULL) {
            std::cout << "Could not find raw UTF-8 byte tokens in vocab" << std::endl;
            return false;
        }

        std::vector<std::string> empty_media;

        // 1) Incomplete lead byte followed immediately by EOS must stop on EOS
        // instead of resetting has_next_token forever.
        {
            ctx.params.sampling.temp = 0.0f;
            ctx.params.sampling.logit_bias.clear();
            ctx.params.sampling.logit_bias.push_back({ eos, 1000.0f });
            ctx.params.sampling.logit_bias.push_back({ tok_c3, 500.0f });
            ctx.params.n_predict = 10;
            ctx.n_min_predict = 1; // step 0 holds back EOS -> picks tok_c3; step 1 picks EOS

            ctx.completion->rewind();
            if (!ctx.completion->initSampling()) return false;
            ctx.params.prompt = "Hello";
            ctx.completion->loadPrompt(empty_media);
            ctx.completion->beginCompletion();

            int steps = 0;
            while (ctx.completion->has_next_token && steps < 20) {
                ctx.completion->doCompletion();
                steps++;
            }
            ctx.completion->endCompletion();
            ctx.n_min_predict = -1;

            if (steps != 2 || !ctx.completion->stopped_eos || ctx.completion->stopped_limit ||
                ctx.completion->generated_text != "\xEF\xBF\xBD") {
                std::cout << "EOS case failed: steps=" << steps
                          << " eos=" << ctx.completion->stopped_eos
                          << " limit=" << ctx.completion->stopped_limit << std::endl;
                return false;
            }
        }

        // 2) Split UTF-8 character at n_predict=1 extends by 1 token to finish "é".
        {
            ctx.params.sampling.temp = 0.0f;
            ctx.params.sampling.penalty_present = 100.0f;
            ctx.params.sampling.penalty_last_n = 8;
            ctx.params.sampling.logit_bias.clear();
            ctx.params.sampling.logit_bias.push_back({ tok_c3, 50.0f });
            ctx.params.sampling.logit_bias.push_back({ tok_a9, 40.0f });
            ctx.params.sampling.logit_bias.push_back({ eos, -INFINITY });
            ctx.params.n_predict = 1;

            ctx.completion->rewind();
            if (!ctx.completion->initSampling()) return false;
            ctx.params.prompt = "Hello";
            ctx.completion->loadPrompt(empty_media);
            ctx.completion->beginCompletion();

            int steps = 0;
            while (ctx.completion->has_next_token && steps < 20) {
                ctx.completion->doCompletion();
                steps++;
            }
            ctx.completion->endCompletion();
            ctx.params.sampling.penalty_present = 0.0f;

            if (steps != 2 || !ctx.completion->stopped_limit ||
                ctx.completion->generated_text != "\xC3\xA9") {
                std::cout << "Extension case failed: steps=" << steps
                          << " limit=" << ctx.completion->stopped_limit
                          << " text_len=" << ctx.completion->generated_text.size() << std::endl;
                return false;
            }
        }

        // 3) Repeated lead bytes past n_predict=1 cap at 3 extra tokens (4 total).
        {
            ctx.params.sampling.temp = 0.0f;
            ctx.params.sampling.logit_bias.clear();
            ctx.params.sampling.logit_bias.push_back({ tok_c3, 1000.0f });
            ctx.params.sampling.logit_bias.push_back({ eos, -INFINITY });
            ctx.params.n_predict = 1;

            ctx.completion->rewind();
            if (!ctx.completion->initSampling()) return false;
            ctx.params.prompt = "Hello";
            ctx.completion->loadPrompt(empty_media);
            ctx.completion->beginCompletion();

            int steps = 0;
            while (ctx.completion->has_next_token && steps < 20) {
                ctx.completion->doCompletion();
                steps++;
            }
            ctx.completion->endCompletion();

            if (steps != 4 || !ctx.completion->stopped_limit) {
                std::cout << "Cap case failed: steps=" << steps
                          << " limit=" << ctx.completion->stopped_limit << std::endl;
                return false;
            }
        }

        // 4) Incomplete lead byte when hitting context_full must stop instead of spinning.
        {
            llama_rn_context small_ctx;
            common_params params;
            params.model.path = "../tiny-random-llama.gguf";
            params.n_ctx = 16;
            params.n_batch = 16;
            params.cpuparams.n_threads = 1;
            params.n_gpu_layers = 0;
            params.no_kv_offload = true;
            params.ctx_shift = false;
            if (!small_ctx.loadModel(params)) return false;

            small_ctx.params.sampling.temp = 0.0f;
            small_ctx.params.sampling.logit_bias.clear();
            small_ctx.params.sampling.logit_bias.push_back({ tok_c3, 1000.0f });
            small_ctx.params.sampling.logit_bias.push_back({ eos, -INFINITY });
            small_ctx.params.n_predict = 64;

            small_ctx.completion->rewind();
            if (!small_ctx.completion->initSampling()) return false;
            small_ctx.params.prompt = "Hello";
            small_ctx.completion->loadPrompt(empty_media);
            small_ctx.completion->beginCompletion();

            int steps = 0;
            while (small_ctx.completion->has_next_token && steps < 64) {
                small_ctx.completion->doCompletion();
                steps++;
            }
            small_ctx.completion->endCompletion();

            if (!small_ctx.completion->context_full || small_ctx.completion->stopped_limit ||
                steps >= 64) {
                std::cout << "context_full case failed: steps=" << steps
                          << " context_full=" << small_ctx.completion->context_full
                          << " limit=" << small_ctx.completion->stopped_limit << std::endl;
                return false;
            }
        }

        return true;
    } catch (const std::exception& e) {
        std::cout << "Exception: " << e.what() << std::endl;
        return false;
    }
}

// A failed llama_decode() must throw, or completion() resolves as if the model
// had nothing to say (#451). The abort callback makes it fail on demand.
bool test_decode_failure_throws() {
    try {
        llama_rn_context ctx;

        common_params params;
        params.model.path = "../tiny-random-llama.gguf";
        params.n_ctx = 512;
        params.n_batch = 128;
        params.n_parallel = 2; // split cache: 256 cells per sequence
        params.kv_unified = false;
        params.cpuparams.n_threads = 1;
        params.n_gpu_layers = 0;
        params.no_kv_offload = true;
        params.sampling.ignore_eos = true;
        if (!ctx.loadModel(params)) return false;

        bool fail = false;
        llama_set_abort_callback(ctx.ctx, [](void * data) { return *(bool *) data; }, &fail);

        auto *c = ctx.completion;
        // Returns whether it threw; fail_at < 0 never fails
        auto run = [&](const std::string & prompt, int fail_at, int & tokens) {
            tokens = 0;
            c->rewind();
            ctx.params.prompt = prompt;
            ctx.params.n_predict = fail_at < 0 ? 400 : 8;
            if (!c->initSampling()) throw std::runtime_error("sampling");
            c->beginCompletion();
            bool threw = false;
            try {
                c->loadPrompt({});
                while (c->has_next_token) {
                    fail = tokens == fail_at;
                    if (c->doCompletion().tok != -1) tokens++;
                }
            } catch (const std::exception &) {
                threw = true;
            }
            fail = false;
            c->endCompletion();
            return threw;
        };

        int tokens = 0;
        if (!run("Hello", 0, tokens) || tokens != 0) {
            std::cout << "no throw when the prompt fails" << std::endl;
            return false;
        }
        if (!run("Hello", 3, tokens) || tokens != 3) {
            std::cout << "no throw when a generated token fails" << std::endl;
            return false;
        }

        common_params embd_params;
        embd_params.embedding = true;
        bool embedding_threw = false;
        fail = true;
        try {
            c->embedding(embd_params);
        } catch (const std::exception &) {
            embedding_threw = true;
        }
        fail = false;
        if (!embedding_threw || c->is_predicting) {
            std::cout << "embedding: threw=" << embedding_threw << " busy=" << c->is_predicting << std::endl;
            return false;
        }

        // A full cache is not a failure once there is text, and the context still works
        if (run("Hello", -1, tokens) || tokens == 0 || !c->context_full) {
            std::cout << "full cache: tokens=" << tokens << " context_full=" << c->context_full << std::endl;
            return false;
        }

        // A prompt over 256 cells but under n_ctx has no text to return
        std::string long_prompt;
        while (common_tokenize(ctx.ctx, long_prompt, true).size() < 300) long_prompt += " a";
        if (!run(long_prompt, -1, tokens)) {
            std::cout << "no throw when the prompt does not fit" << std::endl;
            return false;
        }
        return true;
    } catch (const std::exception& e) {
        std::cout << "Exception: " << e.what() << std::endl;
        return false;
    }
}

int main() {
    std::cout << "Starting rnllama API tests..." << std::endl;
    std::cout << "Using test model: ../tiny-random-llama.gguf" << std::endl;
    std::cout << "=========================" << std::endl;

    TestResults results;

    // Run all tests
    results.run_test("Context Creation and Model Loading", test_context_creation_and_model_loading());
    results.run_test("Tokenization", test_tokenization());
    results.run_test("Response Format Grammar Follows Generation Prompt", test_response_format_grammar_follows_generation_prompt());
    results.run_test("Completion", test_completion());
    results.run_test("Completion Generation Timing", test_completion_generation_timing());
    results.run_test("Completion Probabilities Reset Between Completions", test_completion_probabilities_reset_between_completions());
    results.run_test("Logit Bias Forces Token", test_logit_bias_forces_token());
    results.run_test("Dynamic Temperature", test_dynamic_temperature());
    results.run_test("n_min_predict Holds Back EOS", test_n_min_predict_holds_back_eos());
    results.run_test("n_probs Post-Sampling vs Raw", test_n_probs_post_sampling_vs_raw());
    results.run_test("Graceful Context Init Failure", test_context_init_failure_is_graceful());
    results.run_test("Utility Functions", test_utilities());
    results.run_test("draft-simple Completion", test_draft_simple_completion());
    results.run_test("draft-simple Rejects Hybrid", test_draft_simple_rejects_hybrid());
    results.run_test("Draft Init Failure Keeps Cache Consistent", test_draft_init_failure_keeps_cache_consistent());
    results.run_test("Bench After Completion", test_bench_after_completion());
    results.run_test("Incomplete UTF-8 Termination", test_incomplete_utf8_termination());
    results.run_test("Decode Failure Throws", test_decode_failure_throws());

    // Print summary
    results.print_summary();

    // Return appropriate exit code
    return (results.passed_tests == results.total_tests) ? 0 : 1;
}
