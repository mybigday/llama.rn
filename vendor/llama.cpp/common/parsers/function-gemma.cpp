#include "parsers.h"

// FunctionGemma - uses <start_function_call>call:name{...}<end_function_call>
namespace {

struct function_gemma_dialect final : common_chat_dialect {
    const char * name() const override { return "FunctionGemma"; }

    common_chat_params init(
            const common_chat_template & tmpl,
            const autoparser::generation_params & inputs) const override;
};

common_chat_params function_gemma_dialect::init(
        const common_chat_template & tmpl,
        const autoparser::generation_params & inputs) const {
    common_chat_params data;

    data.prompt            = common_chat_template_direct_apply_impl(tmpl, inputs);
    data.generation_prompt = common_chat_template_generation_prompt_impl(tmpl, inputs);

    auto has_tools       = inputs.tools.is_array() && !inputs.tools.empty();
    auto include_grammar = has_tools && inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE;

    if (!has_tools || inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_NONE) {
        data.format = COMMON_CHAT_FORMAT_CONTENT_ONLY;
        return data;
    }

    data.format           = COMMON_CHAT_FORMAT_PEG_NATIVE;
    data.preserved_tokens = {
        "<start_function_call>",
        "<end_function_call>",
    };

    auto parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        auto generation_prompt = p.prefix(data.generation_prompt, "<start_function_call>");
        auto tool_choice = p.choice();

        foreach_function(inputs.tools, [&](size_t tool_index, const json & tool) {
            const auto & function = tool.at("function");
            std::string  name     = function.at("name");
            const auto   schema   = common_chat_tool_parameters(function);

            auto tool_parser = p.tool(
                p.tool_open(
                    p.literal("<start_function_call>call:") +
                    p.tool_name(p.literal(name))) +
                p.tool_args(p.schema(p.json(), "tool-" + std::to_string(tool_index) + "-schema", schema)) +
                p.tool_close(p.literal("<end_function_call>"))
            );

            tool_choice |= p.rule("tool-" + std::to_string(tool_index), tool_parser);
        });

        auto tool_calls = p.trigger_rule("tool-call",
            inputs.parallel_tool_calls ? p.one_or_more(tool_choice) : tool_choice);
        return generation_prompt + tool_calls + p.end();
    });

    data.parser = parser;

    if (include_grammar) {
        data.grammar_lazy = inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_AUTO;
        data.grammar      = build_grammar([&](const common_grammar_builder & builder) {
            parser.build_grammar(builder, data.grammar_lazy);
        });

        data.grammar_triggers = {
            { COMMON_GRAMMAR_TRIGGER_TYPE_WORD, "<start_function_call>" }
        };
    }

    return data;
}

} // namespace

std::unique_ptr<common_chat_dialect> common_chat_dialect_function_gemma(const common_chat_template & tmpl) {
    if (tmpl.source().find("<start_function_call>") != std::string::npos) {
        return std::make_unique<function_gemma_dialect>();
    }
    return nullptr;
}
