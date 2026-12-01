#ifndef RN_SLOT_H
#define RN_SLOT_H

#include "common.h"
#include "llama.h"
#include "rn-llama.h"
#include "sampling.h"
#include "speculative.h"
#include <deque>
#include <vector>
#include <string>
#include <functional>

namespace rnllama {

// Forward declarations
struct llama_rn_context;
struct completion_token_output;
struct completion_chat_output;

// Slot timings result
struct slot_timings {
    int32_t cache_n = -1;                  // Number of prompt tokens from cache

    int32_t prompt_n = -1;                 // Number of prompt tokens processed
    double prompt_ms = 0.0;                // Total time for prompt processing (ms)
    double prompt_per_token_ms = 0.0;      // Time per prompt token (ms)
    double prompt_per_second = 0.0;        // Tokens per second for prompt processing

    int32_t predicted_n = -1;              // Number of tokens generated
    double predicted_ms = 0.0;             // Total time for token generation (ms)
    double predicted_per_token_ms = 0.0;   // Time per generated token (ms)
    double predicted_per_second = 0.0;     // Tokens per second for generation
};

// Slot task types
enum llama_rn_slot_task_type {
    SLOT_TASK_TYPE_COMPLETION = 0,
    SLOT_TASK_TYPE_EMBEDDING,
    SLOT_TASK_TYPE_RERANK,
    SLOT_TASK_TYPE_DECISION,
};

// Slot states
enum llama_rn_slot_state {
    SLOT_STATE_IDLE = 0,           // Available for new requests
    SLOT_STATE_PROCESSING_PROMPT,  // Processing input tokens
    SLOT_STATE_GENERATING,         // Generating output tokens
    SLOT_STATE_DONE                // Completed (ready for cleanup)
};

// Per-slot completion state
struct llama_rn_slot {
    // Slot identification
    int32_t id;                    // Slot index (0 to n_parallel-1)
    int32_t request_id;            // Unique request identifier
    llama_rn_slot_state state;
    llama_rn_slot_task_type task_type; // Current task type assigned to slot

    // Context management
    llama_rn_context* parent_ctx;  // Parent context reference
    int32_t n_ctx;                 // Context size for this slot
    llama_pos n_past;              // Number of tokens processed
    int32_t n_decoded;             // Tokens generated so far
    int32_t n_remaining;           // Tokens left to generate (-1 = unlimited)
    int32_t i_batch;               // Position in current batch

    // Token management
    std::vector<llama_token> prompt_tokens;
    std::vector<llama_token> cache_tokens;  // For KV cache reuse
    std::vector<llama_token> generated_tokens;
    std::string generated_text;
    utf8_stream_gate utf8_gate;
    generated_token_index token_index;  // token ids of generated_text, for the chat parser

    // Clear per-request generation text state (gate + accumulated text)
    void clear_generation_state() {
        utf8_gate.reset();
        token_index.reset();
        generated_text.clear();
    }

    // Multimodal state (per-slot)
    std::vector<std::string> bitmap_past_hashes;  // For multimodal KV cache reuse
    std::vector<std::string> media_paths;         // Media paths for deferred processing
    std::string prompt_text;                      // Original prompt text for media processing
    bool media_processed;                         // Flag indicating if media has been processed
    // First token, sampled right after media ingest while the context logits
    // still belong to processMedia's final decode - process_batch() overwrites
    // them with other slots' tokens before sample_and_callback runs
    llama_token media_pending_token = LLAMA_TOKEN_NULL;

    // Completion state (migrated from llama_rn_context_completion)
    std::string prefill_text;
    std::vector<completion_token_output> generated_token_probs;
    size_t num_prompt_tokens;
    size_t num_tokens_predicted;
    std::vector<llama_token> embd;
    bool incomplete;
    bool context_full;
    bool truncated;
    bool stopped_eos;
    bool stopped_word;
    bool stopped_limit;
    std::string stopping_word;
    std::vector<std::string> stop_words;  // Stop words for this slot
    std::string error_message;             // Error message if completion failed

    // Chat parsing state
    int current_chat_format;
    common_reasoning_format current_reasoning_format;
    std::string current_generation_prompt;
    std::string current_chat_parser;  // Serialized PEG parser for chat output parsing
    prompt_chat_input generation_prompt_input;
    prompt_chat_input prefill_input;

    // Sampling context (per-slot)
    common_params params_storage;
    common_params* params;
    bool post_sampling_probs = true;
    int32_t n_min_predict = -1;    // tokens before the end of generation may be sampled
    common_sampler* ctx_sampling;

    // Speculative decoding context (MTP or classic draft-simple).
    common_speculative *spec = nullptr;
    llama_context *spec_ctx = nullptr;
    bool spec_is_shared = false;
    common_batch spec_batch;
    llama_tokens spec_prompt;
    llama_token spec_id_last = LLAMA_TOKEN_NULL;
    llama_pos spec_n_past = 0;
    llama_tokens spec_draft;
    std::deque<llama_token> spec_pending_tokens;
    size_t num_draft_tokens;
    size_t num_draft_tokens_accepted;

    // Timing
    int64_t t_start_process;       // Start time for processing (us)
    int64_t t_start_generation;    // Start time for generation (us)
    int64_t t_last_used;           // Last time slot was used (us)

    // Timing metrics
    int32_t n_prompt_tokens_cache;     // Number of prompt tokens from cache
    int32_t n_prompt_tokens_processed; // Number of prompt tokens processed
    double t_prompt_processing;        // Time for prompt processing (seconds)
    double t_token_generation;         // Time for token generation (seconds)

    // Cancellation flag (per-slot)
    bool is_interrupted;

    // Flag to indicate prompt processing just finished (timing needs to be calculated after decode)
    bool prompt_processing_finished;

    // Token callback (per-slot)
    std::function<void(const completion_token_output&)> on_token_callback;

    // Completion callback (per-slot)
    std::function<void(llama_rn_slot*)> on_complete_callback;

    // Embedding task state
    int embd_normalize;
    std::function<void(int32_t, const std::vector<float>&)> on_embedding_callback;

    // Rerank task state
    std::function<void(int32_t, const std::vector<float>&)> on_rerank_callback;
    std::vector<std::vector<llama_token>> rerank_prompt_tokens;
    std::vector<float> rerank_scores;
    size_t rerank_current_index;

    // Decision task state, evaluated by the slot manager outside of the shared batch
    std::shared_ptr<llama_rn_decision_job> decision_job;

    // State management (per-slot)
    std::string load_state_path;      // Path to load state from before processing
    std::string save_state_path;      // Path to save state to after completion
    std::string save_prompt_state_path; // Path to save prompt state to after prompt processing
    int32_t load_state_size;          // Number of tokens to load (0 or -1 = all tokens)
    int32_t save_state_size;          // Number of tokens to save (0 or -1 = all tokens)
    bool save_prompt_state_pending;   // Save prompt checkpoint before generation
    llama_pos save_prompt_state_tokens; // Prompt token count to save

    // Constructor
    llama_rn_slot();

    // Destructor
    ~llama_rn_slot();

    // Methods
    void reset();                          // Reset to IDLE state
    void load_prompt(const std::vector<llama_token>& tokens);
    bool has_next_token() const;
    completion_token_output get_next_token();
    completion_chat_output parseChatOutput(bool is_partial);
    bool should_use_mtp() const;
    void reset_speculative();
    void init_mtp();
    void eval_mtp_prompt();
    bool refill_mtp_tokens();
    completion_token_output next_token_mtp();

    // Timing methods
    slot_timings get_timings() const;      // Get timing information for this slot

    // State methods
    bool load_state();             // Load state into this slot's sequence
    bool save_state();             // Save state from this slot's sequence
    bool save_prompt_state_checkpoint();  // Save prompt checkpoint

    // Trim this slot's sequence memory to [0, n_keep) so decoding can resume
    // at position n_keep. Falls back to a full sequence clear when the memory
    // cannot be rolled back (recurrent/hybrid beyond the rollback ring) or
    // when SWA pruning already dropped positions the resumed window needs.
    // tokens_have_media: whether the token list backing [0, n_keep) holds
    // LLAMA_TOKEN_NULL placeholders - only then may an M-RoPE frontier
    // legitimately sit below n_keep. Returns the position decoding must
    // resume from (n_keep, or 0 after a fallback clear).
    llama_pos reconcile_memory_to(llama_pos n_keep, bool tokens_have_media);
};

} // namespace rnllama

#endif /* RN_SLOT_H */
