#include "rn-llama.h"
#include "ggml-cpu.h"
#include "rn-tts.h"
#include "rn-mtmd.hpp"
#include "rn-completion.h"
#include "rn-slot-manager.h"
#include "rn-common.hpp"

// Include multimodal support
#include "tools/mtmd/mtmd.h"
#include "tools/mtmd/mtmd-helper.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#if !defined(_MSC_VER)
#include <cxxabi.h>
#endif
#include <fstream>
#include <iterator>
#include <typeinfo>

#if defined(__ANDROID__)
#include <android/set_abort_message.h>
#endif

namespace rnllama {

std::string current_exception_message() {
    try {
        throw;
    } catch (const std::exception & e) {
        return e.what();
    } catch (...) {
#if defined(_MSC_VER)
        // MSVC / clang-cl: no Itanium C++ ABI (<cxxabi.h>) to query the type.
        return "Unknown error";
#else
        // Objective-C exceptions land here too; their type name is the class name.
        const std::type_info * type = abi::__cxa_current_exception_type();
        if (type == nullptr) {
            return "Unknown error";
        }
        int status = 0;
        char * demangled = abi::__cxa_demangle(type->name(), nullptr, nullptr, &status);
        std::string name = (status == 0 && demangled != nullptr) ? demangled : type->name();
        std::free(demangled);
        return "Unknown error (exception type: " + name + ")";
#endif
    }
}

namespace {

void populate_lora_metadata(common_adapter_lora_info &la) {
    if (la.ptr == nullptr) {
        la.task_name.clear();
        la.prompt_prefix.clear();
        return;
    }

    char buf[1024];
    llama_adapter_meta_val_str(la.ptr, "adapter.lora.task_name", buf, sizeof(buf));
    la.task_name = buf;
    llama_adapter_meta_val_str(la.ptr, "adapter.lora.prompt_prefix", buf, sizeof(buf));
    la.prompt_prefix = buf;
}

void clear_init_lora_ownership(common_init_result_ptr &llama_init) {
    if (llama_init != nullptr) {
        // common_init_from_params() owns adapters loaded during init. Once runtime
        // adapter state changes, those original handles should be released too.
        llama_init->lora().clear();
    }
}

bool has_speculative_type(const common_params_speculative &speculative, common_speculative_type type) {
    return std::find(speculative.types.begin(), speculative.types.end(), type) != speculative.types.end();
}

} // namespace

size_t backend_dev_count() {
    return ggml_backend_dev_count();
}

ggml_backend_dev_t backend_dev_get(size_t index) {
    return ggml_backend_dev_get(index);
}

const char * backend_dev_name(ggml_backend_dev_t dev) {
    return dev ? ggml_backend_dev_name(dev) : nullptr;
}

enum ggml_backend_dev_type backend_dev_type(ggml_backend_dev_t dev) {
    return ggml_backend_dev_type(dev);
}

const char * backend_dev_reg_name(ggml_backend_dev_t dev) {
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    return reg ? ggml_backend_reg_name(reg) : nullptr;
}

std::string backend_dev_device_id(ggml_backend_dev_t dev) {
    if (!dev) {
        return "";
    }
    ggml_backend_dev_props props;
    ggml_backend_dev_get_props(dev, &props);
    return props.device_id ? props.device_id : "";
}

void add_n_cpu_moe_overrides(int n, std::vector<llama_model_tensor_buft_override> & overrides) {
    llm_add_n_cpu_ffn_overrides(n, LLM_FFN_EXPS_REGEX, overrides);
}

bool read_gguf_file_info(const std::string & path, gguf_file_info & info,
                         const std::vector<std::string> & skip) {
    struct gguf_init_params params = {
        /*.no_alloc = */ false,
        /*.ctx      = */ NULL,
    };
    struct gguf_context * ctx = gguf_init_from_file(path.c_str(), params);
    if (!ctx) {
        return false;
    }
    info.version = gguf_get_version(ctx);
    info.alignment = gguf_get_alignment(ctx);
    info.data_offset = gguf_get_data_offset(ctx);
    const int n_kv = gguf_get_n_kv(ctx);
    info.kv.clear();
    info.kv.reserve(n_kv);
    info.arr_lengths.clear();
    for (int i = 0; i < n_kv; ++i) {
        const char * key = gguf_get_key(ctx, i);
        // gguf_kv_to_str flattens a whole array into one string, with no length
        // bound by default. For a tokenizer that is megabytes of std::string
        // built here and dropped by the caller, which only ever wanted to know
        // how many entries there were. Record the count and skip the text.
        if (std::find(skip.begin(), skip.end(), key) != skip.end()) {
            if (gguf_get_kv_type(ctx, i) == GGUF_TYPE_ARRAY) {
                info.arr_lengths.emplace_back(key, gguf_get_arr_n(ctx, i));
            }
            continue;
        }
        info.kv.emplace_back(key, gguf_kv_to_str(ctx, i));
    }
    gguf_free(ctx);
    return true;
}

json get_backend_devices_info() {
    return backend_devices_info();
}

// ggml only prints its fatal assertion message to stderr, which logcat does not capture, so an
// Android crash report would carry just a SIGABRT backtrace. Forward the message to the platform
// log (and to the tombstone) before the process aborts.
static void ggml_abort_log_callback(const char *message) {
    log("ERROR", "ggml_abort", 0, "%s", message);
#if defined(__ANDROID__)
    android_set_abort_message(message);
#else
    fprintf(stderr, "%s\n", message);
#endif
}

void install_ggml_abort_handler() {
    ggml_set_abort_callback(ggml_abort_log_callback);
}

static const std::vector<ggml_type> kv_cache_types = {
    GGML_TYPE_F32,
    GGML_TYPE_F16,
    GGML_TYPE_BF16,
    GGML_TYPE_Q8_0,
    GGML_TYPE_Q4_0,
    GGML_TYPE_Q4_1,
    GGML_TYPE_IQ4_NL,
    GGML_TYPE_Q5_0,
    GGML_TYPE_Q5_1,
};

ggml_type kv_cache_type_from_str(const std::string & s) {
    if (s.empty()) {
        return GGML_TYPE_F16; // Default to F16 if empty string
    }

    for (const auto & type : kv_cache_types) {
        if (ggml_type_name(type) == s) {
            return type;
        }
    }

    // Return default type instead of throwing to avoid crashes
    return GGML_TYPE_F16;
}

enum llama_flash_attn_type flash_attn_type_from_str(const std::string & s) {
    if (s == "on") {
        return LLAMA_FLASH_ATTN_TYPE_ENABLED;
    }
    if (s == "off") {
        return LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }
    return LLAMA_FLASH_ATTN_TYPE_AUTO;
}


void log(const char *level, const char *function, int line,
                       const char *format, ...)
{
    va_list args;
    #if defined(__ANDROID__)
        char prefix[256];
        snprintf(prefix, sizeof(prefix), "%s:%d %s", function, line, format);

        va_start(args, format);
        android_LogPriority priority;
        if (strcmp(level, "ERROR") == 0) {
            priority = ANDROID_LOG_ERROR;
        } else if (strcmp(level, "WARNING") == 0) {
            priority = ANDROID_LOG_WARN;
        } else if (strcmp(level, "INFO") == 0) {
            priority = ANDROID_LOG_INFO;
        } else {
            priority = ANDROID_LOG_DEBUG;
        }
        __android_log_vprint(priority, "RNLlama", prefix, args);
        va_end(args);
    #else
        printf("[%s] %s:%d ", level, function, line);
        va_start(args, format);
        vprintf(format, args);
        va_end(args);
        printf("\n");
    #endif
}

std::string token_piece_to_output_string(const std::string & piece)
{
    std::string out = piece;
    // if the size is 1 and first bit is 1, meaning it's a partial character
    //   (size > 1 meaning it's already a known token)
    if (out.size() == 1 && (out[0] & 0x80) == 0x80)
    {
        std::stringstream ss;
        ss << std::hex << (out[0] & 0xff);
        std::string res(ss.str());
        out = "byte: \\x" + res;
    }
    else if (!utf8_is_well_formed(out))
    {
        out = utf8_sanitize(out);
    }
    return out;
}

// format incomplete utf-8 multibyte character for output
std::string tokens_to_output_formatted_string(const llama_context *ctx, const llama_token token)
{
    return token_piece_to_output_string(token == -1 ? "" : common_token_to_piece(ctx, token));
}

std::string tokens_to_str(llama_context *ctx, const std::vector<llama_token>::const_iterator begin, const std::vector<llama_token>::const_iterator end)
{
    std::string ret;
    for (auto it = begin; it != end; ++it)
    {
        ret += common_token_to_piece(ctx, *it);
    }
    return ret;
}

bool model_uses_mrope(const llama_model *model) {
    if (model == nullptr) {
        return false;
    }
    const enum llama_rope_type rope = llama_model_rope_type(model);
    return rope == LLAMA_ROPE_TYPE_MROPE || rope == LLAMA_ROPE_TYPE_IMROPE;
}

static std::string state_meta_path(const std::string &state_path) {
    return state_path + ".meta";
}

void write_state_meta(const std::string &state_path, const std::vector<std::string> &bitmap_hashes) {
    const std::string meta_path = state_meta_path(state_path);
    if (bitmap_hashes.empty()) {
        std::remove(meta_path.c_str());
        return;
    }
    // Write-through-temp + rename so an interrupted write can never leave a
    // stale sidecar describing a different state file
    const std::string tmp_path = meta_path + ".tmp";
    {
        std::ofstream out(tmp_path, std::ios::trunc);
        if (!out.is_open()) {
            LOG_WARNING("Failed to write state metadata: %s", tmp_path.c_str());
            std::remove(meta_path.c_str()); // fail closed: no metadata beats wrong metadata
            return;
        }
        out << "rnllama-state-meta v1\n" << bitmap_hashes.size() << "\n";
        for (const auto &hash : bitmap_hashes) {
            out << hash << "\n";
        }
        out.flush();
        if (!out.good()) {
            LOG_WARNING("Failed to write state metadata: %s", tmp_path.c_str());
            out.close();
            std::remove(tmp_path.c_str());
            std::remove(meta_path.c_str());
            return;
        }
    }
    if (std::rename(tmp_path.c_str(), meta_path.c_str()) != 0) {
        LOG_WARNING("Failed to replace state metadata: %s", meta_path.c_str());
        std::remove(tmp_path.c_str());
        std::remove(meta_path.c_str());
    }
}

std::vector<std::string> read_state_meta(const std::string &state_path) {
    std::vector<std::string> hashes;
    std::ifstream in(state_meta_path(state_path));
    if (!in.is_open()) {
        return hashes;
    }
    std::string line;
    if (!std::getline(in, line) || line != "rnllama-state-meta v1") {
        return hashes;
    }
    size_t count = 0;
    if (!std::getline(in, line)) {
        return hashes;
    }
    try {
        count = std::stoul(line);
    } catch (const std::exception &) {
        return hashes;
    }
    for (size_t i = 0; i < count && std::getline(in, line); i++) {
        hashes.push_back(line);
    }
    if (hashes.size() != count) {
        hashes.clear(); // truncated sidecar - treat as absent
    }
    return hashes;
}

// Well-formed UTF-8 lead bytes and the range of their first continuation
// byte (Unicode 15.0, table 3-7). The restricted first-continuation ranges
// exclude overlong encodings, UTF-16 surrogates and values > U+10FFFF.
// Returns the sequence length, or 0 for anything that cannot start a
// multi-byte sequence (ASCII, continuation bytes, invalid leads).
static size_t utf8_lead_info(unsigned char c, unsigned char & lo, unsigned char & hi)
{
    lo = 0x80; hi = 0xBF;
    if (c >= 0xC2 && c <= 0xDF) { return 2; }
    if (c == 0xE0)              { lo = 0xA0; return 3; }
    if (c >= 0xE1 && c <= 0xEC) { return 3; }
    if (c == 0xED)              { hi = 0x9F; return 3; }
    if (c >= 0xEE && c <= 0xEF) { return 3; }
    if (c == 0xF0)              { lo = 0x90; return 4; }
    if (c >= 0xF1 && c <= 0xF3) { return 4; }
    if (c == 0xF4)              { hi = 0x8F; return 4; }
    return 0;
}

size_t utf8_incomplete_suffix_length(const std::string & text)
{
    const size_t n = text.size();

    // the lead of an incomplete sequence can be at most 3 bytes from the end
    for (size_t back = 1; back <= 3 && back <= n; ++back) {
        const unsigned char c = text[n - back];
        if ((c & 0xC0) == 0x80) {
            continue;
        }
        unsigned char lo, hi;
        const size_t seq_len = utf8_lead_info(c, lo, hi);
        if (seq_len == 0 || back >= seq_len) {
            return 0; // not a lead, or the sequence is already complete/dead
        }
        // the continuations seen so far must be in range for this lead
        for (size_t k = 1; k < back; ++k) {
            const unsigned char cc = text[n - back + k];
            if (cc < (k == 1 ? lo : 0x80) || cc > (k == 1 ? hi : 0xBF)) {
                return 0;
            }
        }
        return back;
    }

    return 0; // lone continuation bytes at the end are dead, not incomplete
}

bool utf8_is_well_formed(const std::string & text)
{
    const size_t n = text.size();
    size_t i = 0;
    while (i < n) {
        const unsigned char c = text[i];
        if (c < 0x80) {
            i++;
            continue;
        }
        unsigned char lo, hi;
        const size_t seq_len = utf8_lead_info(c, lo, hi);
        if (seq_len == 0 || i + seq_len > n) {
            return false;
        }
        for (size_t k = 1; k < seq_len; ++k) {
            const unsigned char cc = text[i + k];
            if (cc < (k == 1 ? lo : 0x80) || cc > (k == 1 ? hi : 0xBF)) {
                return false;
            }
        }
        i += seq_len;
    }
    return true;
}

std::string utf8_sanitize(const std::string & text)
{
    std::string out;
    out.reserve(text.size());

    const size_t n = text.size();
    size_t i = 0;
    while (i < n) {
        const unsigned char c = text[i];
        if (c < 0x80) {
            out += (char) c;
            i++;
            continue;
        }

        unsigned char lo, hi;
        const size_t seq_len = utf8_lead_info(c, lo, hi);
        // seq_len == 0: stray continuation byte or invalid lead (0xC0/0xC1/0xF5..0xFF)

        if (seq_len == 0) {
            out += "\xEF\xBF\xBD"; // U+FFFD replacement character
            i++;
            continue;
        }

        // consume the maximal valid subpart of the sequence
        size_t k = 1;
        while (k < seq_len && i + k < n) {
            const unsigned char cc = text[i + k];
            if (cc < (k == 1 ? lo : 0x80) || cc > (k == 1 ? hi : 0xBF)) {
                break;
            }
            k++;
        }

        if (k == seq_len) {
            out.append(text, i, seq_len);
        } else {
            out += "\xEF\xBF\xBD";
        }
        i += k;
    }

    return out;
}

std::string utf8_stream_gate::feed(const std::string & piece)
{
    pending += piece;

    const size_t hold = utf8_incomplete_suffix_length(pending);
    const size_t ready_len = pending.size() - hold;
    std::string ready = utf8_sanitize(pending.substr(0, ready_len));
    pending.erase(0, ready_len);
    return ready;
}

std::string utf8_stream_gate::finish()
{
    if (pending.empty()) {
        return {};
    }
    std::string tail = utf8_sanitize(pending);
    pending.clear();
    return tail;
}

std::string generated_token_index::append(std::string & text, utf8_stream_gate & gate, const std::string & piece, llama_token token)
{
    const std::string emitted = gate.feed(piece);

    // The text is cut where a stop word begins: forget the tokens past its end
    while (!starts.empty() && starts.back().first >= text.size()) {
        starts.pop_back();
    }

    if (token != LLAMA_TOKEN_NULL && !emitted.empty()) {
        size_t start = emitted.size() > piece.size() ? emitted.size() - piece.size() : 0;
        // A piece that completes a character the gate was holding starts in the
        // middle of it: the token goes to the first byte of that character
        while (start > 0 && (static_cast<unsigned char>(emitted[start]) & 0xC0) == 0x80) {
            start--;
        }
        starts.emplace_back(text.size() + start, token);
    }

    text += emitted;
    return emitted;
}

common_chat_input generated_token_index::chat_input(const std::string & text) const
{
    common_chat_input input(text);
    for (const auto & [pos, token] : starts) {
        if (pos < input.tokens.size()) {
            input.tokens[pos] = token;
        }
    }
    return input;
}

const common_chat_input & prompt_chat_input::get(const llama_vocab * vocab, const std::string & text)
{
    if (input.text != text) {
        input = vocab ? common_chat_input_tokenize(vocab, text) : common_chat_input(text);
    }
    return input;
}


void llama_rn_context::cleanupThreadpools() {
    if (ctx != nullptr && (threadpool != nullptr || threadpool_batch != nullptr)) {
        llama_detach_threadpool(ctx);
    }

    if (threadpool_batch != nullptr) {
        ggml_threadpool_free(threadpool_batch);
        threadpool_batch = nullptr;
    }

    if (threadpool != nullptr) {
        ggml_threadpool_free(threadpool);
        threadpool = nullptr;
    }
}

bool llama_rn_context::attachThreadpoolsIfAvailable() {
    if (ctx == nullptr) {
        return false;
    }

    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (cpu_dev == nullptr) {
        LOG_WARNING("No CPU backend available; skipping threadpool attachment");
        return false;
    }

    cleanupThreadpools();

    ggml_threadpool_params tpp =
        ggml_threadpool_params_from_cpu_params(params.cpuparams);
    ggml_threadpool_params tpp_batch =
        ggml_threadpool_params_from_cpu_params(params.cpuparams_batch);

    if (tpp.n_threads <= 0) {
        LOG_WARNING("Skipping threadpool attachment (n_threads = %d)", tpp.n_threads);
        return false;
    }

    bool need_batch_pool =
        !ggml_threadpool_params_match(&tpp, &tpp_batch) && tpp_batch.n_threads > 0;

    ggml_threadpool *new_batch = nullptr;
    if (need_batch_pool) {
        new_batch = ggml_threadpool_new(&tpp_batch);
        if (new_batch == nullptr) {
            LOG_WARNING("Failed to create batch threadpool (n_threads=%d)", tpp_batch.n_threads);
            return false;
        }
        tpp.paused = true;
    }

    ggml_threadpool *new_threadpool = ggml_threadpool_new(&tpp);
    if (new_threadpool == nullptr) {
        LOG_WARNING("Failed to create threadpool (n_threads=%d)", tpp.n_threads);
        if (new_batch != nullptr) {
            ggml_threadpool_free(new_batch);
        }
        return false;
    }

    llama_attach_threadpool(ctx, new_threadpool, new_batch);
    threadpool = new_threadpool;
    threadpool_batch = new_batch;
    LOG_INFO("Attached ggml threadpool (n_threads=%d, n_threads_batch=%d)",
             tpp.n_threads,
             threadpool_batch ? tpp_batch.n_threads : tpp.n_threads);
    return true;
}

llama_rn_context::~llama_rn_context() {
    // Disable parallel mode first (cleans up slot_manager)
    disableParallelMode();

    removeLoraAdapters();
    cleanupThreadpools();

    if (completion != nullptr) {
        delete completion;
        completion = nullptr;
    }

    releaseMultimodal();
    releaseVocoder();
}

bool llama_rn_context::loadModel(common_params &params_)
{
    removeLoraAdapters();
    draft_model.reset();
    params = params_;

    // common_init_from_params() now creates its threadpools directly, so CPU
    // defaults must be resolved just as the upstream CLI parser resolves them.
    // In particular, n_threads_batch=-1 means "inherit n_threads"; passing -1
    // to ggml_threadpool_new underflows its worker count.
    postprocess_cpu_params(params.cpuparams);
    postprocess_cpu_params(params.cpuparams_batch, &params.cpuparams);

    // Ensure n_parallel is set to a reasonable default for parallel decoding support
    // This sets n_seq_max in the context, which cannot be changed later
    if (params.n_parallel < 1) {
        params.n_parallel = 8; // Default to support up to 8 parallel slots
        LOG_INFO("Setting n_parallel to default: %d (enables up to %d parallel slots)", params.n_parallel, params.n_parallel);
    } else {
        LOG_INFO("Using n_parallel: %d (enables up to %d parallel slots)", params.n_parallel, params.n_parallel);
    }

    llama_init = common_init_from_params(params);
    model = llama_init != nullptr ? llama_init->model() : nullptr;
    ctx = llama_init != nullptr ? llama_init->context() : nullptr;

    // common_init_from_params() can fail after loading the model but before
    // constructing the context, so both pointers must be validated here.
    if (model == nullptr || ctx == nullptr) {
        if (model == nullptr) {
            LOG_ERROR("unable to load model: %s", params_.model.path.c_str());
        } else {
            LOG_ERROR("unable to initialize context for model: %s", params_.model.path.c_str());
        }
        return false;
    }
    default_samplers = params.sampling.samplers;
    {
        const llama_vocab * vocab = llama_model_get_vocab(model);
        eog_tokens.clear();
        for (llama_token t = 0; t < llama_vocab_n_tokens(vocab); ++t) {
            if (llama_vocab_is_eog(vocab, t)) eog_tokens.push_back(t);
        }
    }

    // Load the draft model for embedded MTP drafts and for classic standalone draft models
    // (draft-simple) alike. Gating this on MTP alone silently disabled speculation for
    // draft-simple pairs: the app reported draft_tokens = 0 with no error at all.
    if (params.speculative.has_dft() &&
        (has_speculative_type(params.speculative, COMMON_SPECULATIVE_TYPE_DRAFT_MTP) ||
         has_speculative_type(params.speculative, COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE))) {
        const auto & draft_params = params.speculative.draft;
        common_params params_dft = params;
        params_dft.devices = draft_params.devices;
        params_dft.model = draft_params.mparams;
        params_dft.n_gpu_layers = draft_params.n_gpu_layers;
        params_dft.cache_type_k = draft_params.cache_type_k;
        params_dft.cache_type_v = draft_params.cache_type_v;
        params_dft.tensor_buft_overrides = draft_params.tensor_buft_overrides;

        if (draft_params.cpuparams.n_threads > 0) {
            params_dft.cpuparams.n_threads = draft_params.cpuparams.n_threads;
            params_dft.cpuparams_batch.n_threads = draft_params.cpuparams_batch.n_threads;
        }

        auto mparams_dft = common_model_params_to_llama(params_dft);
        LOG_INFO("Loading draft model: %s", params_dft.model.path.c_str());
        draft_model.reset(llama_model_load_from_file(params_dft.model.path.c_str(), mparams_dft));
        if (draft_model == nullptr) {
            LOG_ERROR("unable to load draft model: %s", params_dft.model.path.c_str());
            return false;
        }
    }

    templates = common_chat_templates_init(model, params.chat_template);
    n_ctx = llama_n_ctx(ctx);

    // Init-time adapters are already loaded and applied by common_init_from_params().
    // Mirror the resulting adapter metadata so getLoadedLoraAdapters() reflects reality
    // without forcing a second load/apply pass in the JSI layer.
    lora = params.lora_adapters;
    owned_lora.clear();
    for (auto &la : lora) {
        populate_lora_metadata(la);
    }

    // Log the actual n_seq_max that was set
    uint32_t n_seq_max = llama_n_seq_max(ctx);
    LOG_INFO("Context initialized with n_seq_max = %u", n_seq_max);

    // Initialize completion context
    if (completion != nullptr) {
        delete completion;
    }
    completion = new llama_rn_context_completion(this);

    try {
        decision.init(model);
    } catch (const std::exception & e) {
        // the model stays usable for anything else, decide() reports that it cannot answer
        LOG_ERROR("failed to init decision model: %s", e.what());
        decision.type   = COMMON_DECISION_TYPE_UNKNOWN;
        decision.legacy = false;
        decision.error  = e.what();
    }

    // Initialize context shift flag
    LOG_INFO("ctx_shift: %s", params.ctx_shift ? "enabled" : "disabled");

    // We can uncomment for debugging or after this fix: https://github.com/ggerganov/llama.cpp/pull/11101
    // LOG_INFO("%s\n", common_params_get_system_info(params).c_str());

    return true;
}

bool llama_rn_context::canGenerateText() const {
    return decision.can_generate_text();
}

std::string llama_rn_context::modelName() const {
    char buf[256];
    if (llama_model_meta_val_str(model, "general.name", buf, sizeof(buf)) > 0) {
        return buf;
    }
    const std::string & path = params.model.path;
    return path.substr(path.find_last_of("/\\") + 1);
}

mtmd_context * llama_rn_context::decisionMtmdContext() const {
    return isMultimodalEnabled() ? mtmd_wrapper->mtmd_ctx : nullptr;
}

json llama_rn_context::decide(const json & body) {
    if (!decision.is_decision_model()) {
        throw std::runtime_error("This model is not a decision model");
    }
    if (parallel_mode_enabled) {
        // clearing the memory would drop the sequences of the slots
        throw std::runtime_error("Parallel mode is enabled, use parallel.decide()");
    }
    const auto request = decision.parse_request(to_common_json(body));
    decision.check_context(ctx);
    mtmd_context * mctx = decisionMtmdContext();
    const auto prompts = decision.fill_prompts(request, mctx);

    // the prompts take over the completion's sequence
    llama_memory_t mem = llama_get_memory(ctx);
    auto reset = [&]() {
        clearCache(true);
        if (completion != nullptr) {
            completion->rewind();
        }
    };
    reset();

    std::vector<std::vector<float>> scores;
    llama_rn_decision_cache cache;
    try {
        for (const auto & prompt : prompts) {
            scores.push_back(llama_rn_decision_eval(ctx, 0, prompt, cache, mctx));
        }
    } catch (...) {
        reset();
        throw;
    }
    reset();

    return from_common_json(decision.format_result(request, prompts, scores, modelName()));
}

bool llama_rn_context::hasDraftModel() const {
    return draft_model != nullptr;
}

llama_model * llama_rn_context::getMTPDraftModel() const {
    return draft_model != nullptr ? draft_model.get() : model;
}

llama_context * llama_rn_context::createMTPDraftContext(const common_params &params_for_context) const {
    llama_model * model_dft = getMTPDraftModel();
    if (model_dft == nullptr || ctx == nullptr) {
        return nullptr;
    }

    auto cparams = common_context_params_to_llama(common_base_params_to_speculative(params_for_context));

    // An embedded MTP draft lives on an MTP-type context tied to the target context
    // (ctx_other) and uses rollback sequences; a classic standalone draft model
    // (draft-simple) needs a regular, independent context with its own KV cache.
    const bool is_mtp = has_speculative_type(params_for_context.speculative, COMMON_SPECULATIVE_TYPE_DRAFT_MTP);
    cparams.ctx_type = is_mtp ? LLAMA_CONTEXT_TYPE_MTP : LLAMA_CONTEXT_TYPE_DEFAULT;
    if (is_mtp) {
        cparams.n_rs_seq = 0;
        cparams.ctx_other = ctx;
    }

    return llama_init_from_model(model_dft, cparams);
}


bool llama_rn_context::validateModelChatTemplate(bool use_jinja, const char *name) const {
    const char * tmpl = llama_model_chat_template(model, name);
    if (tmpl == nullptr) {
      return false;
    }
    return common_chat_verify_template(tmpl, use_jinja);
}

// Whether the chat template's non-lazy grammar accepts its own generation
// prompt, fed the way common_sampler_init() does.
static bool grammar_accepts_generation_prompt(const llama_vocab * vocab, const common_chat_params & chat) {
    if (vocab == nullptr || chat.grammar.empty() || chat.grammar_lazy || chat.generation_prompt.empty()) {
        return true;
    }
    llama_sampler * grammar = llama_sampler_init_grammar(vocab, chat.grammar.c_str(), "root");
    if (grammar == nullptr) {
        return true;
    }
    bool accepted = true;
    try {
        const std::vector<llama_token> tokens = common_tokenize(vocab, chat.generation_prompt, false, true);
        for (size_t i = 0; i < tokens.size(); i++) {
            const std::string piece = common_token_to_piece(vocab, tokens[i], true);
            if (i == 0 && !piece.empty() && std::isspace((unsigned char) piece[0]) &&
                !std::isspace((unsigned char) chat.generation_prompt[0])) {
                continue; // leading space added by the tokenizer
            }
            llama_sampler_accept(grammar, tokens[i]);
        }
    } catch (const std::exception &) {
        accepted = false;
    }
    llama_sampler_free(grammar);
    return accepted;
}

common_chat_params llama_rn_context::getFormattedChatWithJinja(
        const std::string& messages,
        const std::string& chat_template,
        const std::string& json_schema,
        const std::string& tools,
        const bool& parallel_tool_calls,
        const std::string& tool_choice,
        const bool& enable_thinking,
        const std::string& reasoning_format,
        const bool& add_generation_prompt,
        const std::string& now_str,
        const std::map<std::string, std::string>& chat_template_kwargs,
        const bool& force_pure_content
) const {
    common_chat_templates_inputs inputs;
    inputs.use_jinja = true;
    inputs.messages = common_chat_msgs_parse_oaicompat(common_json::parse(messages));
    auto useTools = !tools.empty();
    if (useTools) {
        inputs.tools = common_chat_tools_parse_oaicompat(common_json::parse(tools));
    }
    inputs.parallel_tool_calls = parallel_tool_calls;
    if (!tool_choice.empty()) {
        inputs.tool_choice = common_chat_tool_choice_parse_oaicompat(common_json(tool_choice), inputs.tools);
    }
    if (!json_schema.empty()) {
        inputs.json_schema = json_schema;
    }
    inputs.enable_thinking = enable_thinking;
    inputs.reasoning_format = common_reasoning_format_from_name(reasoning_format);
    inputs.add_generation_prompt = add_generation_prompt;

    // Handle now parameter - parse timestamp or use current time
    if (!now_str.empty()) {
        try {
            // Try to parse as timestamp (seconds since epoch)
            auto timestamp = std::stoll(now_str);
            inputs.now = std::chrono::system_clock::from_time_t(timestamp);
        } catch (...) {
            // If parsing fails, use current time
            inputs.now = std::chrono::system_clock::now();
        }
    }

    inputs.chat_template_kwargs = chat_template_kwargs;
    inputs.force_pure_content = force_pure_content;

    // If chat_template is provided, create new one and use it (probably slow)
    common_chat_templates_ptr custom_templates;
    if (!chat_template.empty()) {
        custom_templates = common_chat_templates_init(model, chat_template);
    }
    const common_chat_templates * tmpls = custom_templates ? custom_templates.get() : templates.get();

    common_chat_params chat = common_chat_templates_apply(tmpls, inputs);

    // Without reasoning extraction some templates' grammars miss the thinking
    // block the template puts in the generation prompt (e.g. Qwen3 with
    // thinking disabled) and reject it: fall back to extracting.
    const llama_vocab * vocab = model ? llama_model_get_vocab(model) : nullptr;
    if (inputs.reasoning_format == COMMON_REASONING_FORMAT_NONE &&
        !grammar_accepts_generation_prompt(vocab, chat)) {
        inputs.reasoning_format = COMMON_REASONING_FORMAT_AUTO;
        common_chat_params extracted = common_chat_templates_apply(tmpls, inputs);
        if (grammar_accepts_generation_prompt(vocab, extracted)) {
            return extracted;
        }
    }
    return chat;
}

std::string llama_rn_context::getFormattedChat(
  const std::string &messages,
  const std::string &chat_template
) const {
    common_chat_templates_inputs inputs;
    inputs.messages = common_chat_msgs_parse_oaicompat(common_json::parse(messages));
    inputs.use_jinja = false;

    // If chat_template is provided, create new one and use it (probably slow)
    if (!chat_template.empty()) {
        auto tmps = common_chat_templates_init(model, chat_template);
        return common_chat_templates_apply(tmps.get(), inputs).prompt.str();
    } else {
        return common_chat_templates_apply(templates.get(), inputs).prompt.str();
    }
}

llama_rn_tokenize_result llama_rn_context::tokenize(const std::string &text, const std::vector<std::string> &media_paths, bool add_special) {
  if (media_paths.size() > 0) {
      if (!isMultimodalEnabled()) {
          throw std::runtime_error("Multimodal is not enabled but media paths are provided");
      }
      auto result = tokenizeWithMedia(mtmd_wrapper, text, media_paths);
      mtmd_input_chunks_free(result.chunks);
      llama_rn_tokenize_result tokenize_result;
      tokenize_result.tokens = result.tokens;
      tokenize_result.has_media = true;
      tokenize_result.bitmap_hashes = result.bitmap_hashes;
      tokenize_result.chunk_pos = result.chunk_pos;
      tokenize_result.chunk_pos_media = result.chunk_pos_media;
      return tokenize_result;
  }
  if (add_special) {
      // Same rule as loadPrompt
      add_special = llama_vocab_get_add_bos(llama_model_get_vocab(model)) || llama_model_has_encoder(model);
  }
  std::vector<llama_token> text_tokens;
  text_tokens = common_tokenize(ctx, text, add_special, /* parse_special= */ true);
  llama_rn_tokenize_result tokenize_result;
  tokenize_result.tokens = text_tokens;
  tokenize_result.has_media = false;
  tokenize_result.bitmap_hashes = {};
  tokenize_result.chunk_pos = {};
  tokenize_result.chunk_pos_media = {};
  return tokenize_result;
}

void llama_rn_context::applyLoraAdapters(std::vector<common_adapter_lora_info> lora) {
    if (model == nullptr || ctx == nullptr) {
        throw std::runtime_error("Cannot apply LoRA adapters: context is not initialized");
    }

    std::vector<llama_adapter_lora_ptr> loaded_adapters;
    loaded_adapters.reserve(lora.size());

    for (auto &la : lora) {
        llama_adapter_lora_ptr adapter(llama_adapter_lora_init(model, la.path.c_str()));
        if (adapter == nullptr) {
            throw std::runtime_error(
                "Failed to apply LoRA adapter '" + la.path +
                "'. Check native logs for the detailed loader error. The adapter may not match the loaded base model."
            );
        }

        la.ptr = adapter.get();
        populate_lora_metadata(la);
        loaded_adapters.emplace_back(std::move(adapter));
    }

    common_set_adapter_lora(ctx, lora);
    this->lora = std::move(lora);
    clear_init_lora_ownership(llama_init);
    owned_lora = std::move(loaded_adapters);
}

void llama_rn_context::removeLoraAdapters() {
    if (ctx != nullptr) {
        std::vector<common_adapter_lora_info> empty_lora;
        common_set_adapter_lora(ctx, empty_lora); // apply empty list
    }

    this->lora.clear();
    clear_init_lora_ownership(llama_init);
    owned_lora.clear();
}

std::vector<common_adapter_lora_info> llama_rn_context::getLoadedLoraAdapters() {
    return this->lora;
}

bool llama_rn_context::initMultimodal(const std::string &mmproj_path, bool use_gpu, int image_min_tokens, int image_max_tokens) {
    try {
        mtmd_wrapper = new llama_rn_context_mtmd(mmproj_path, use_gpu, model, ctx, params, has_multimodal, params, image_min_tokens, image_max_tokens);
        return true;
    } catch (const std::exception& e) {
        LOG_ERROR("[DEBUG] Failed to initialize multimodal: %s", e.what());
        return false;
    }
}

void llama_rn_context::holdBackEndOfGeneration(int idx) const {
    float * logits = llama_get_logits_ith(ctx, idx);
    if (logits == nullptr) return;
    for (llama_token t : eog_tokens) logits[t] = -INFINITY;
}

bool llama_rn_context::isMultimodalEnabled() const {
    return mtmd_wrapper != nullptr && mtmd_wrapper->isEnabled(has_multimodal);
}

bool llama_rn_context::isMultimodalSupportVision() const {
    return isMultimodalEnabled() && mtmd_wrapper->supportVision();
}

bool llama_rn_context::isMultimodalSupportAudio() const {
    return isMultimodalEnabled() && mtmd_wrapper->supportAudio();
}

llama_rn_context::asr_capabilities llama_rn_context::getASRCapabilities() const {
    if (!isMultimodalSupportAudio()) {
        throw std::runtime_error("Multimodal audio is not enabled, initialize it with an audio projector");
    }
    asr_capabilities cap;
    // A decoder-only model takes any number of audio chunks; an encoder-decoder
    // one rejects audio the projector splits (see processMedia).
    if (llama_model_has_encoder(model) && llama_model_has_decoder(model)) {
        cap.max_segment_seconds = std::max(0, mtmd_get_audio_chunk_len(mtmd_wrapper->mtmd_ctx));
    }
    return cap;
}

// Length in seconds of an audio file or data: URI, 0 if unknown
static double asr_audio_length(const std::string &audio) {
    std::string buf;
    if (audio.compare(0, 5, "data:") == 0) {
        const size_t comma = audio.find(',');
        if (comma == std::string::npos) return 0.0;
        const auto data = base64_decode(audio.substr(comma + 1));
        buf.assign(data.begin(), data.end());
    } else {
        std::ifstream f(audio, std::ios::binary);
        if (!f) return 0.0;
        buf.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    }
    mtmd_helper_media_meta meta;
    if (mtmd_helper_get_media_meta((const unsigned char *) buf.data(), buf.size(), rnllama::media_init_opt(), &meta) != 0) {
        return 0.0;
    }
    return meta.duration > 0 ? meta.duration : 0.0;
}

llama_rn_context::asr_prompt llama_rn_context::getASRPrompt(const std::string &audio, const std::string &language, const std::string &prompt) const {
    if (!isMultimodalSupportAudio()) {
        throw std::runtime_error("Multimodal audio is not enabled, initialize it with an audio projector");
    }
    // Mirrors convert_transcriptions_to_chatcmpl (tools/server/server-chat.cpp)
    common_chat_prompt_preset preset = common_chat_get_asr_prompt(templates.get(), language, 0.0, prompt);
    if (preset.needs_audio_length) {
        preset = common_chat_get_asr_prompt(templates.get(), language, asr_audio_length(audio), prompt);
    }
    asr_prompt result;
    result.system = preset.system;
    result.user = (prompt.empty() || preset.has_context) ? preset.user : prompt;
    if (!language.empty() && !preset.has_language) {
        result.user += " (language: " + language + ")";
    }
    result.media_first = preset.media_first;
    return result;
}

void llama_rn_context::releaseMultimodal() {
    if (mtmd_wrapper != nullptr) {
        delete mtmd_wrapper;
        mtmd_wrapper = nullptr;
        has_multimodal = false;
    }
}

std::vector<std::string> llama_rn_context::getMediaHashes() const {
    if (mtmd_wrapper == nullptr) {
        return {};
    }
    return mtmd_wrapper->bitmap_past_hashes;
}

void llama_rn_context::setMediaHashes(const std::vector<std::string> &hashes) {
    if (mtmd_wrapper != nullptr) {
        mtmd_wrapper->bitmap_past_hashes = hashes;
    }
}

bool llama_rn_context::initVocoder(const std::string &vocoder_model_path, int batch_size, bool use_gpu,
                                   const std::vector<std::string> &kv_overrides) {
    (void) batch_size;   // codec.cpp sizes its own decode
    try {
        // One vocoder per context: releaseVocoder() before loading another.
        if (tts_wrapper != nullptr) throw std::runtime_error("a vocoder is already loaded; call releaseVocoder() first");
        std::unique_ptr<llama_rn_context_tts> next(new llama_rn_context_tts(
            vocoder_model_path, params.model.path, use_gpu, kv_overrides, params.cpuparams.n_threads));
        const std::string why = next->checkBackbone(this);
        if (!why.empty()) throw std::runtime_error(why);
        tts_wrapper = next.release();
        has_vocoder = true;
        return true;
    } catch (const std::exception& e) {
        LOG_ERROR("initVocoder: %s", e.what());
        return false;
    }
}

bool llama_rn_context::isVocoderEnabled() const {
    return has_vocoder && tts_wrapper != nullptr;
}

void llama_rn_context::releaseVocoder() {
    if (tts_wrapper != nullptr) {
        delete tts_wrapper;
        tts_wrapper = nullptr;
    }
    has_vocoder = false;
}

// Enable parallel decoding mode
void llama_rn_context::enableParallelMode(int32_t n_parallel, int32_t n_batch) {
    if (ctx == nullptr) {
        LOG_ERROR("Cannot enable parallel mode: context not initialized");
        throw std::runtime_error("Cannot enable parallel mode: context not initialized");
    }

    // Verify n_seq_max is sufficient for requested parallel slots
    uint32_t n_seq_max = llama_n_seq_max(ctx);
    if (n_seq_max < (uint32_t)n_parallel) {
        LOG_ERROR("Context n_seq_max (%u) is less than requested parallel slots (%d). Context was initialized with n_parallel=%d",
                  n_seq_max, n_parallel, params.n_parallel);
        LOG_ERROR("To use %d parallel slots, reinitialize the context with n_parallel >= %d", n_parallel, n_parallel);

        char error_msg[512];
        snprintf(error_msg, sizeof(error_msg),
                "Failed to enable parallel mode with %d slots. Context n_seq_max (%u) is less than requested. "
                "Context was initialized with n_parallel=%d. To use %d parallel slots, reinitialize the context with n_parallel >= %d",
                n_parallel, n_seq_max, params.n_parallel, n_parallel, n_parallel);
        throw std::runtime_error(error_msg);
    }

    // The slots would share one cross attention state (llama-server also forces -np 1)
    if (n_parallel > 1 && llama_model_has_encoder(model) && llama_model_has_decoder(model)) {
        throw std::runtime_error("Encoder-decoder models support only one parallel slot (n_parallel = 1)");
    }

    // If parallel mode is already enabled, reconfigure it
    if (parallel_mode_enabled) {
        LOG_INFO("Reconfiguring parallel mode to %d slots, batch size %d", n_parallel, n_batch);
        // Clean up existing slot manager
        if (slot_manager != nullptr) {
            delete slot_manager;
            slot_manager = nullptr;
        }
    } else {
        LOG_INFO("Enabling parallel mode with %d slots, batch size %d (n_seq_max=%u)", n_parallel, n_batch, n_seq_max);
    }

    // Create slot manager
    slot_manager = new llama_rn_slot_manager(this);
    if (!slot_manager->init(n_parallel, n_batch, n_ctx)) {
        LOG_ERROR("Failed to initialize slot manager");
        delete slot_manager;
        slot_manager = nullptr;

        char error_msg[256];
        snprintf(error_msg, sizeof(error_msg),
                "Failed to initialize slot manager with %d slots and batch size %d",
                n_parallel, n_batch);
        throw std::runtime_error(error_msg);
    }

    parallel_mode_enabled = true;

    LOG_INFO("Parallel mode enabled successfully with %d slots", n_parallel);
}

// Disable parallel decoding mode
void llama_rn_context::disableParallelMode() {
    if (!parallel_mode_enabled) {
        return;
    }

    LOG_INFO("Disabling parallel mode");

    if (slot_manager != nullptr) {
        delete slot_manager;
        slot_manager = nullptr;
    }

    parallel_mode_enabled = false;

    LOG_INFO("Parallel mode disabled");
}

void llama_rn_context::clearCache(bool clear_data) {
    if (ctx == nullptr) {
        LOG_WARNING("Cannot clear cache: context not initialized");
        return;
    }

    auto * kv = llama_get_memory(ctx);
    if (kv == nullptr) {
        LOG_WARNING("Cannot clear cache: memory not available");
        return;
    }

    llama_memory_clear(kv, clear_data);

    // the media the completion evaluated is gone with the memory
    if (mtmd_wrapper != nullptr) {
        mtmd_wrapper->bitmap_past_hashes.clear();
    }

    if (completion != nullptr) {
        completion->embd.clear();
        completion->n_past = 0;
        completion->clearStateCheckpoints();
        LOG_INFO("Cache cleared and completion state reset (clear_data=%s)", clear_data ? "true" : "false");
    } else {
        LOG_INFO("Cache cleared (clear_data=%s)", clear_data ? "true" : "false");
    }
}

}
