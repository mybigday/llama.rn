#ifndef RN_DECISION_H
#define RN_DECISION_H

// Typed decision models (TypeSafe /v1/systemone API): a model answers typed
// questions about a state in one forward pass, no token is generated.
//
// Ported from llama.cpp tools/server/server-decision.{h,cpp} at b11530 (a518119),
// plus eb2b96dd5 "server : tokenize a decision prompt piece by piece when its
// template asks", which is not upstream yet: render() passing {{ sep }} to every
// template and fill_prompt() splitting on it come from that commit.
//
// The blobs ported from, checked by scripts/sync-vendor.sh: when upstream changes
// them, carry the change over and update these lines.
// upstream-blob: tools/server/server-decision.cpp bfe4b4ab7c579ac6d8bfe917d7a8207167403fe4
// upstream-blob: tools/server/server-decision.h a02c7b9eed1a2f886bff675cc189b97bc7bf90c1
//
// The functions keep upstream's names and split so that an upstream change can
// be carried over function by function. What differs:
//   - the per-model branches of upstream are a profile table, see
//     llama_rn_decision_profile_for(): a new model that combines conventions
//     that already exist is one more row, not new code
//   - a template may ask for its prompt to be tokenized piece by piece ({{ sep }})
//     for every type, not only for the joint one, with images too
//   - a label model takes images when its template has a place for them, whatever its
//     type (upstream lets only some types take images; nimble's own prompt has no place)
//   - the decode loop is llama.rn's own (llama_rn_decision_eval), the server's
//     task queue and its shared-prefix grouping are not ported
//   - lfm3-d1 reading up to 16 questions in one pass (set_size(), fill_task_set(),
//     b12887) is not ported: every question keeps its own prompt
//   - cloudflare-clef-omni (b13002: its type, the "audio" alias of "files" and
//     decision_order_media() grouping the media of a joint prompt by kind) is not
//     ported: the model is reported as an unsupported decision type
//   - parse_questions() is not told whether the model has an audio encoder: a spoken
//     question to lfm3-d1-omni without one is rejected when its prompt is built
//   - the media of a prompt that is read from the embeddings output (clef, lfm2-d1-omni)
//     go in one batch with its text, as llama-server's add_prompt_mixed() does
//   - a model with no <arch>.decision.type but a `system_one` template is read the
//     way mybigday's system-one library does (tools/system-one at feat/system-one):
//     the readout is derived from what the model is rather than declared, see
//     init_legacy(). Only the readouts upstream's graphs can serve are taken:
//     letter_slot (causal) and rank_head (a classification head)

#include "common.h"
#include "chat.h"
#include "json.h"

#include <algorithm>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

// mtmd is not among the iOS framework's public headers, and rn-llama.h (which is) includes this one
struct mtmd_context;
struct mtmd_input_chunks;
struct mtmd_bitmap;

// JSON is upstream's common_json here, so that its code carries over as it is;
// the callers convert at the boundary
namespace rnllama {

enum llama_rn_decision_question_type {
    LLAMA_RN_DECISION_QUESTION_CHOICE,
    LLAMA_RN_DECISION_QUESTION_SCORE,
    LLAMA_RN_DECISION_QUESTION_NOUL,
};

// where the score of an option is read
enum llama_rn_decision_readout {
    LLAMA_RN_DECISION_READOUT_LABEL_LOGITS, // logits of one label token per option, at the last prompt token
    LLAMA_RN_DECISION_READOUT_MARKER_EMBD,  // embeddings[column] at one marker token per option, column = question type
    LLAMA_RN_DECISION_READOUT_POINTER,      // scaled dot of the last token's query and the key at each option's marker
    LLAMA_RN_DECISION_READOUT_JOINT,        // all questions in one prompt, the head writes one score per option span
    LLAMA_RN_DECISION_READOUT_POOLED,       // one prompt, the pooled embeddings output holds one score per class
    // system_one (legacy) readouts
    LLAMA_RN_DECISION_READOUT_LETTER_SLOTS, // all questions in one prompt, label logits at the end of each question's segment
    LLAMA_RN_DECISION_READOUT_RANK_HEAD,    // one prompt per option, scored by the classification head (RANK pooling)
};

// the label tokens of LABEL_LOGITS
enum llama_rn_decision_labels {
    LLAMA_RN_DECISION_LABELS_NONE,
    LLAMA_RN_DECISION_LABELS_LETTERS, // A..Z then a..z, every one must be a single token
    LLAMA_RN_DECISION_LABELS_CODES,   // A..Z then AA..ZZ, the ones that are a single token, at most 255
    LLAMA_RN_DECISION_LABELS_MODEL,   // the model's own labels, <arch>.decision.label.N (h2o-lightning)
    LLAMA_RN_DECISION_LABELS_PER_QUESTION, // depend on the question, a group of tokens per option, see d1_labels()
};

// the marker token of MARKER_EMBD and POINTER
enum llama_rn_decision_marker {
    LLAMA_RN_DECISION_MARKER_NONE,
    LLAMA_RN_DECISION_MARKER_VOCAB_MASK, // the vocab's mask token; with truncate_head, the vocab's sep token delimits the options
    LLAMA_RN_DECISION_MARKER_TEXT,       // marker_text, a single special token
};

enum llama_rn_decision_temperature_buckets {
    LLAMA_RN_DECISION_TEMPERATURE_BUCKETS_DEFAULT, // 2, 3_5, 6_10, 11
    LLAMA_RN_DECISION_TEMPERATURE_BUCKETS_SIZE,    // small, mid, large
};

// The conventions a decision type was trained with. Upstream spells each one
// as an `if (type == ...)` branch.
struct llama_rn_decision_profile {
    llama_rn_decision_readout readout = LLAMA_RN_DECISION_READOUT_LABEL_LOGITS;
    llama_rn_decision_labels  labels  = LLAMA_RN_DECISION_LABELS_NONE;
    llama_rn_decision_marker  marker  = LLAMA_RN_DECISION_MARKER_NONE;
    std::string marker_text;

    bool label_texts      = false; // the template is given the label of each option
    bool list_questions   = false; // the template is given all the questions of the request
    bool sort_keys        = false; // the template input has its object keys sorted
    bool text_input       = false; // state, instructions and options are flattened to text (kev)
    bool noul_true_first  = false; // noul options are [true, false] instead of [false, true]
    bool noul_criteria_order = false; // noul options are in the order of the criteria keys, if given (vllm-decision2)
    bool choice_sorted    = false; // choice options are in the order of their keys
    bool reverse_variant  = false; // a choice is also shown in reverse order, the two are averaged
    bool truncate_head    = false; // question and options are cut to <arch>.decision.max_head_tokens
    bool image_input      = false; // the prompt has a place for images
    bool audio_input      = false; // the prompt has a place for one audio clip, instead of images
    bool video_input      = false; // a state part may be a video, its frames are seen without the soundtrack (lfm3-d1)
    bool spoken_questions = false; // a question's instructions may be an input_audio part (lfm3-d1-omni)
    bool null_state       = false; // the state may be null, e.g. to ask about the media only
    bool noul_yes_no      = false; // a noul also takes its descriptions under "no" and "yes"
    bool escape_special   = false; // special tokens written in the input, keys included, are not parsed as such
    bool break_special    = false; // special token texts written in the input are broken with a zero-width space (lfm3-d1)
    bool media_raw_probs  = false; // the temperatures are not applied to an answer about media
    bool strict_payload   = false; // state, instructions and descriptions must be text, an object or an array
    bool canonical_legend = false; // non-string score descriptions are returned as canonical JSON text
    bool h2o_render       = false; // the template is given texts rendered the way the h2o reference shim does
    bool joint_per_question = false; // JOINT: one prompt per question, not one for the whole request
    bool no_prefix_cache  = false; // a prompt is never evaluated as a continuation of the previous one
    bool optional_instructions = false; // the instructions may be left out, the template has a default
    bool forbids_instructions = false; // the task is part of the prompt, an instructions is not used (minicpm-ocr-jev)
    bool state_must_be_text = false; // the state must be a string (minicpm-ocr-jev: the OCR text)
    bool single_question  = false;   // the model answers exactly one question (minicpm-ocr-jev)
    bool labels_alpha2    = false; // per-question codes are A..Z then AA, AB.. instead of A..Z then 00..99 (lfm3-d1)
    bool score_median     = false; // a score answer is the median level, not the expected value (lfm3-d1)
    bool confidence_entropy  = false; // the confidence is the normalized entropy (vllm-decision2, vllm-d3)
    bool confidence_max_prob = false; // the confidence is the probability of the answer (lfm3-d1)
    size_t n_images_required = 0;  // if set, a request must carry exactly this many images (minicpm-ocr-jev)
    size_t score_levels_min = 2;   // the bounds of a score question's criteria array
    size_t score_levels_max = 10;
    size_t n_noul_ratings = 0;     // if set, noul is the expected value of a rating scale of that many labels

    // if set, the texts of the tokens with these attributes are collected at init (quoted_spellings):
    // h2o-lightning quotes them in the input, lfm3-d1 breaks them with a zero-width space
    uint32_t quoted_attrs    = 0;
    size_t   quoted_min_size = 0;

    // if set, the pieces of the prompt are cut to their budgets, the media and the text share max_tokens,
    // see fill_prompt_budget(); max_tokens_image and max_tokens_audio cap the text after the media
    size_t max_tokens       = 0;
    size_t max_tokens_image = 0;
    size_t max_tokens_audio = 0;

    llama_rn_decision_temperature_buckets temperature_buckets = LLAMA_RN_DECISION_TEMPERATURE_BUCKETS_DEFAULT;
};

// the profile of a type, false if the type is not supported
bool llama_rn_decision_profile_for(common_decision_type type, llama_rn_decision_profile & profile);

const char * llama_rn_decision_type_name(common_decision_type type);

struct llama_rn_decision_option {
    std::string key;
    common_json description; // null if not provided
};

struct llama_rn_decision_question {
    std::string id;
    llama_rn_decision_question_type type;
    common_json instructions;
    std::vector<llama_rn_decision_option> options; // in the order of the model outputs
};

// A piece of a system_one state: text, or text and images tokenized by mtmd
struct llama_rn_decision_piece {
    std::vector<llama_token>           tokens;
    std::shared_ptr<mtmd_input_chunks> chunks;
};

// One prompt to evaluate, and where its result is read
struct llama_rn_decision_prompt {
    size_t question = 0; // index in the request, unused by a joint prompt
    size_t variant  = 0;

    std::vector<llama_token> tokens;
    // a prompt with images is evaluated from its chunks, tokens is then empty; a prompt that is
    // tokenized piece by piece ({{ sep }}) has one list per piece, evaluated in order
    std::vector<std::shared_ptr<mtmd_input_chunks>> chunks;
    // system_one with images: the state, segment by segment, evaluated before tokens (the
    // question blocks, whose slots are relative to them)
    std::vector<llama_rn_decision_piece> state_pieces;
    // a prompt read from the embeddings output, with media: these chunks, then tokens, all in one
    // batch; the positions that are read count the tokens of the media first
    std::shared_ptr<mtmd_input_chunks> media;

    // text and media tokens, the state pieces included
    size_t n_tokens() const;

    std::vector<llama_token> labels;  // LABEL_LOGITS: logits of these tokens, at the last token
    std::vector<int32_t>     label_groups; // LABEL_LOGITS: if set, labels per output, the output is their max
    std::vector<int32_t>     slots;   // LETTER_SLOTS: where each question's labels are read
    std::vector<int32_t>     slot_n_labels; // LETTER_SLOTS: how many labels each slot reads
    bool                     pooled = false; // RANK_HEAD: the score is the sequence's pooled output
    std::vector<int32_t>     markers; // MARKER_EMBD, POINTER: prompt positions of the options
    int32_t                  column  = 0;
    int32_t                  pointer = -1; // POINTER: prompt position of the query

    std::vector<int32_t> span;       // JOINT: span id of each token, 0 if none, see llama_batch_ext_set_pool_span()
    std::vector<int32_t> span_types; // JOINT: llama_pool_span_type of span k at index k - 1
    int32_t              n_scores = 0; // POOLED: values the pooled output holds

    bool no_prefix_cache = false; // the sequence is cleared before this prompt, whatever it holds

    bool need_embd() const {
        return !markers.empty() || !span.empty() || pooled;
    }

    // first prompt position that is read, -1 if only the last token is
    int32_t pos_first() const {
        if (!span.empty() || pooled) {
            return 0;
        }
        if (!slots.empty()) {
            return *std::min_element(slots.begin(), slots.end());
        }
        int32_t pos = pointer;
        for (const int32_t marker : markers) {
            pos = pos < 0 ? marker : std::min(pos, marker);
        }
        return pos;
    }
};

struct llama_rn_decision_request {
    common_json state;
    std::vector<llama_rn_decision_question> questions;
    std::vector<std::string> images; // file paths or data URLs, of images or audio clips
};

struct llama_rn_decision_context {
    common_decision_type      type = COMMON_DECISION_TYPE_NONE;
    // what <arch>.decision.type says, kept when type falls back to UNKNOWN: it decides whether
    // common_init put the context in embedding mode
    common_decision_type      declared_type = COMMON_DECISION_TYPE_NONE;
    llama_rn_decision_profile profile;
    size_t                    n_options_max = 0;
    bool                      legacy = false; // a system_one model, see init_legacy()
    std::string               error;          // why a decision model cannot be used, if type is UNKNOWN

    // read the "<arch>.decision.*" metadata, type stays NONE if the model has none
    // throws if the model is a decision model that cannot be used
    void init(const llama_model * model);

    bool is_supported() const {
        return legacy || (type != COMMON_DECISION_TYPE_NONE && type != COMMON_DECISION_TYPE_UNKNOWN);
    }

    bool is_decision_model() const {
        return legacy || type != COMMON_DECISION_TYPE_NONE;
    }

    // all the questions are answered from one prompt
    bool is_joint() const {
        return profile.readout == LLAMA_RN_DECISION_READOUT_JOINT ||
               profile.readout == LLAMA_RN_DECISION_READOUT_LETTER_SLOTS;
    }

    // throws if the context cannot serve the readout, e.g. rank_head without RANK pooling
    void check_context(llama_context * ctx) const;

    // false if the model runs in embedding mode for its readout and has no logits to sample
    bool can_generate_text() const;

    // model.decision of the JS API, null if the model is not a decision model
    common_json info() const;

    // throws std::invalid_argument on bad input
    llama_rn_decision_request parse_request(const common_json & body) const;

    // number of prompts that are evaluated to answer this question, each one shows the options in a different order
    size_t n_variants(const llama_rn_decision_question & question) const;

    // all the prompts of a request, the ones that start alike next to each other
    // mctx: the multimodal context, only used if the request has images (nullptr if not initialized)
    std::vector<llama_rn_decision_prompt> fill_prompts(const llama_rn_decision_request & request, mtmd_context * mctx) const;

    // scores: the raw model outputs of each prompt, in the order of fill_prompts()
    common_json format_result(
            const llama_rn_decision_request & request,
            const std::vector<llama_rn_decision_prompt> & prompts,
            const std::vector<std::vector<float>> & scores,
            const std::string & model_name) const;

private:
    const llama_vocab * vocab = nullptr;
    std::shared_ptr<const common_chat_template> tmpl; // the "systemone" template

    std::map<std::string, float> temperatures; // "<type>" or "<type>.<n_options bucket>"
    std::map<size_t, std::vector<float>> score_bias; // added to the scores of a score question, by number of levels

    std::vector<llama_token> labels;
    std::vector<std::string> label_texts;

    // the texts of the tokens with profile.quoted_attrs, longest first, and their first bytes
    std::vector<std::string> quoted_spellings;
    std::string              quoted_first;

    llama_token token_marker      = LLAMA_TOKEN_NULL;
    llama_token token_sep         = LLAMA_TOKEN_NULL;
    std::string text_marker;
    size_t      max_head_tokens   = 0;
    size_t      max_option_tokens = 48;

    // system_one
    std::string legacy_separator = "\x1e"; // system_one.segment_separator
    std::string bos_text;
    std::string eos_text;
    bool        labels_are_default = false;

    void init_legacy(const llama_model * model, const char * tmpl_src);
    std::vector<std::string> render_legacy(const common_json & inp) const;
    std::vector<llama_rn_decision_prompt> fill_prompts_legacy(const llama_rn_decision_request & request, mtmd_context * mctx) const;

    std::vector<llama_rn_decision_question> parse_questions(const common_json & body) const;
    common_json parse_state(const common_json & body, std::vector<std::string> & images) const;
    // the state as the model reads it, done once per request; returns the state for most models
    common_json prepare_state(const common_json & state) const;

    // the texts of the tokens with these attributes, quoted_spellings and quoted_first
    void init_quoted_spellings(uint32_t attrs, size_t min_size);
    // LFM3_D1: a zero-width space after the first character of each special token text (d1 prompt.py: plain)
    std::string d1_break(const std::string & text) const;
    // H2O_LIGHTNING: the input of the template, its texts are rendered as the reference shim does
    common_json render_h2o(const common_json & state, const llama_rn_decision_question & question) const;
    std::string h2o_cut_state(const std::string & text) const;
    std::string h2o_quote(const std::string & text) const;

    std::string render(
            const common_json & state,
            const std::vector<llama_rn_decision_question> & questions,
            const llama_rn_decision_question & question,
            size_t variant,
            size_t n_images,
            bool is_audio = false) const;
    common_json render_options(const llama_rn_decision_question & question, size_t variant) const;
    size_t n_outputs(const llama_rn_decision_question & question) const;

    llama_rn_decision_prompt fill_prompt(
            const llama_rn_decision_request & request,
            size_t i_question,
            size_t variant,
            mtmd_context * mctx,
            const std::vector<const mtmd_bitmap *> & bitmaps) const;
    // only_question >= 0: a joint prompt for that question alone (joint_per_question)
    llama_rn_decision_prompt fill_prompt_joint(
            const llama_rn_decision_request & request,
            mtmd_context * mctx,
            const std::vector<const mtmd_bitmap *> & bitmaps,
            int32_t only_question = -1) const;
    void fill_prompt_laya(std::vector<llama_token> & tokens, const llama_rn_decision_question & question, llama_rn_decision_prompt & prompt) const;
    void fill_prompt_budget(
            const llama_rn_decision_request & request,
            size_t i_question,
            size_t variant,
            mtmd_context * mctx,
            const std::vector<const mtmd_bitmap *> & bitmaps,
            llama_rn_decision_prompt & prompt) const;
    void fill_labels(const llama_rn_decision_question & question, llama_rn_decision_prompt & prompt) const;
    // LABELS_PER_QUESTION: label text and tokens of each option
    void d1_labels(const llama_rn_decision_question & question, std::vector<std::string> & texts, std::vector<std::vector<llama_token>> & groups) const;

    float get_temperature(const llama_rn_decision_question & question) const;
    double get_decision_confidence(llama_rn_decision_question_type type, const std::vector<double> & probs) const;
    common_json format_answer(const llama_rn_decision_question & question, const std::vector<std::vector<float>> & scores, bool has_media) const;
};

// What a sequence holds from the previous prompt, so that the next one evaluates only what
// differs from it. Empty for a cleared sequence.
struct llama_rn_decision_cache {
    std::vector<llama_token>                        tokens; // a text prompt
    std::vector<std::shared_ptr<mtmd_input_chunks>> chunks; // a prompt with images

    void clear() {
        tokens.clear();
        chunks.clear();
    }
};

// A decision request queued on the slot manager. Its prompts are built and evaluated on the
// processing thread, one prompt per update, so the other slots keep going in between.
struct llama_rn_decision_job {
    llama_rn_decision_request request;
    std::vector<llama_rn_decision_prompt> prompts; // empty until built
    bool                                  prompts_built = false;
    size_t                                next_prompt   = 0;
    std::vector<std::vector<float>>       scores;
    llama_rn_decision_cache               cache;
    // the response, or {"error": message}
    std::function<void(int32_t request_id, const common_json & result)> on_result;
};


// Evaluate one prompt on sequence seq_id and return its raw scores, throws on failure.
// mctx: the multimodal context, needed by a prompt with images.
// cache: what the sequence holds, the common prefix is not evaluated again; updated on return.
std::vector<float> llama_rn_decision_eval(
        llama_context * ctx,
        llama_seq_id seq_id,
        const llama_rn_decision_prompt & prompt,
        llama_rn_decision_cache & cache,
        mtmd_context * mctx = nullptr);

} // namespace rnllama

#endif /* RN_DECISION_H */
