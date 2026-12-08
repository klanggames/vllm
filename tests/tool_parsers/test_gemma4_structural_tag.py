# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Klang tests for the gemma4 structural-tag patch (vllm-project/vllm#50477,
# #53363). They follow the kimi_k3 tests in
# ``tests/tool_parsers/test_structural_tag_registry.py``. They fail on stock
# vLLM v0.32.0 and pass with the patch applied. The argument grammar needs the
# ``gemma`` JSON-schema style from mlc-ai/xgrammar#923, not yet in a release
# (see the README).

from typing import Any

import pytest
from xgrammar import Grammar, StructuralTag
from xgrammar.structural_tag import JSONSchemaFormat, TagFormat
from xgrammar.testing import _is_grammar_accept_string

from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionNamedFunction,
    ChatCompletionNamedToolChoiceParam,
    ChatCompletionRequest,
    ChatCompletionToolsParam,
)
from vllm.exceptions import VLLMValidationError
from vllm.parser.gemma4 import Gemma4Parser
from vllm.parser.parser_manager import ParserManager
from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.tool_parsers.gemma4_engine_tool_parser import Gemma4EngineToolParser
from vllm.tool_parsers.structural_tag_registry import (
    VLLM_BUILTIN_STRUCTURAL_TAG_MODELS,
    get_model_structural_tag,
)
from vllm.v1.structured_output.backend_xgrammar import validate_xgrammar_grammar


class _DummyTokenizer:
    def get_vocab(self):
        return {}

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]


class _VocabTokenizer(_DummyTokenizer):
    def get_vocab(self):
        return {
            "<|tool_call>": 1,
            "<tool_call|>": 2,
            '<|"|>': 3,
            "<|channel>": 4,
            "<channel|>": 5,
        }

    def decode(self, token_ids, **kwargs):
        by_id = {tid: text for text, tid in self.get_vocab().items()}
        return "".join(by_id.get(tid, chr(tid)) for tid in token_ids)


def _tool(
    name: str,
    properties: dict[str, Any],
    required: list[str] | None = None,
    strict: bool | None = True,
) -> ChatCompletionToolsParam:
    parameters: dict[str, Any] = {"type": "object", "properties": properties}
    if required is not None:
        parameters["required"] = required
    function: dict[str, Any] = {"name": name, "parameters": parameters}
    if strict is not None:
        function["strict"] = strict
    return ChatCompletionToolsParam(type="function", function=function)


def _gemma4_tools() -> list[ChatCompletionToolsParam]:
    return [
        _tool(
            "get_weather",
            {"city": {"type": "string"}, "days": {"type": "integer"}},
            ["city"],
        ),
        _tool("run_command", {"command": {"type": "string"}}, ["command"]),
    ]


def _gemma4_call(name: str, args: str) -> str:
    return f"<|tool_call>call:{name}{{{args}}}<tool_call|>"


def _gemma4_grammar(tool_choice, tools=None) -> Grammar:
    tag = get_model_structural_tag(
        model="gemma4",
        tools=tools if tools is not None else _gemma4_tools(),
        tool_choice=tool_choice,
        reasoning=False,
    )
    assert isinstance(tag, StructuralTag)
    return Grammar.from_structural_tag(tag)


def _accepts(tool: ChatCompletionToolsParam, args: str) -> bool:
    grammar = _gemma4_grammar("required", tools=[tool])
    return _is_grammar_accept_string(grammar, _gemma4_call(tool.function.name, args))


def _call_tags(tools: list[ChatCompletionToolsParam]) -> list[TagFormat]:
    tag = get_model_structural_tag(
        model="gemma4", tools=tools, tool_choice="required", reasoning=False
    )
    assert isinstance(tag, StructuralTag)
    calls, _trailer = tag.format.elements
    return calls.tags


def _request(tool_choice, tools=None, **fields: Any) -> ChatCompletionRequest:
    # Send the tools as raw dicts, the same shape as on the wire.
    return ChatCompletionRequest(
        model="gemma4",
        messages=[{"role": "user", "content": "hi"}],
        tools=[
            t.model_dump(exclude_none=True)
            for t in (tools if tools is not None else _gemma4_tools())
        ],
        tool_choice=tool_choice,
        **fields,
    )


def _composed_parser(
    reasoning_parser: str | None = "gemma4", tool_strict_level: str = "auto"
):
    # The parser the server builds from --tool-call-parser gemma4,
    # --enable-auto-tool-choice, the given --reasoning-parser and
    # --tool-strict-level.
    parser_cls = ParserManager.get_parser(
        tool_parser_name="gemma4",
        reasoning_parser_name=reasoning_parser,
        enable_auto_tools=True,
        tool_strict_level=tool_strict_level,
    )
    return parser_cls(_VocabTokenizer())


def _request_grammar(request: ChatCompletionRequest) -> Grammar:
    return Grammar.from_structural_tag(request.structured_outputs.structural_tag)


_JSON_REPLY = {
    "type": "json_schema",
    "json_schema": {
        "name": "reply",
        "schema": {
            "type": "object",
            "properties": {"answer": {"type": "string"}},
            "required": ["answer"],
        },
    },
}

_REASONING_PARSERS = pytest.mark.parametrize(
    "reasoning_parser", ["gemma4", None], ids=["gemma4-reasoning", "tools-only"]
)


def test_gemma4_registered_as_vllm_builtin():
    assert "gemma4" in VLLM_BUILTIN_STRUCTURAL_TAG_MODELS
    assert Gemma4EngineToolParser.structural_tag_model == "gemma4"
    assert not Gemma4EngineToolParser.supports_required_and_named


def test_gemma4_auto_without_strict_is_unconstrained():
    tag = get_model_structural_tag(
        model="gemma4",
        tools=[_tool("get_weather", {"city": {"type": "string"}}, strict=None)],
        tool_choice="auto",
        reasoning=False,
    )
    assert tag is None


def test_gemma4_auto_with_strict_tool_allows_text_and_calls():
    tools = [_tool("get_weather", {"city": {"type": "string"}}, ["city"], strict=True)]
    grammar = _gemma4_grammar("auto", tools=tools)
    assert _is_grammar_accept_string(grammar, "Just answering.")
    assert _is_grammar_accept_string(
        grammar, "One moment. " + _gemma4_call("get_weather", 'city:<|"|>Paris<|"|>')
    )


@pytest.mark.parametrize(
    "body",
    [
        # single call, one string arg
        _gemma4_call("get_weather", 'city:<|"|>Paris<|"|>'),
        # two args, compact form
        _gemma4_call("get_weather", 'city:<|"|>Paris<|"|>,days:3'),
        # string value with spaces and metacharacters
        _gemma4_call("run_command", 'command:<|"|>grep -E "a|b" x.py<|"|>'),
        # two calls back-to-back
        _gemma4_call("get_weather", 'city:<|"|>Paris<|"|>')
        + _gemma4_call("run_command", 'command:<|"|>ls -la<|"|>'),
        # trailing tool-response terminator
        _gemma4_call("get_weather", 'city:<|"|>Paris<|"|>') + "<|tool_response>",
    ],
)
def test_gemma4_required_accepts_valid_tool_calls(body: str):
    assert _is_grammar_accept_string(_gemma4_grammar("required"), body)


@pytest.mark.parametrize(
    "body",
    [
        # required but no call
        "no call here",
        # free text before a required call
        "Let me check. " + _gemma4_call("get_weather", 'city:<|"|>Paris<|"|>'),
        # unknown tool name
        _gemma4_call("get_temperature", 'city:<|"|>x<|"|>'),
        # args out of the sorted property order
        _gemma4_call("get_weather", 'days:3,city:<|"|>Paris<|"|>'),
        # integer arg with a non-numeric value
        _gemma4_call("get_weather", 'city:<|"|>Paris<|"|>,days:abc'),
        # undeclared argument key
        _gemma4_call("get_weather", 'city:<|"|>Paris<|"|>,zzz:<|"|>x<|"|>'),
        # empty args while the schema has required properties
        _gemma4_call("get_weather", ""),
        # unterminated call
        '<|tool_call>call:get_weather{city:<|"|>Paris',
        # trailing junk after the call
        _gemma4_call("get_weather", 'city:<|"|>Paris<|"|>') + "and more text",
    ],
)
def test_gemma4_required_rejects_invalid(body: str):
    assert not _is_grammar_accept_string(_gemma4_grammar("required"), body)


def test_gemma4_schema_without_required_accepts_empty_call():
    tools = [_tool("get_weather", {"city": {"type": "string"}})]
    grammar = _gemma4_grammar("required", tools=tools)
    assert _is_grammar_accept_string(grammar, _gemma4_call("get_weather", ""))


def test_gemma4_tool_without_properties_accepts_only_empty_args():
    tool = _tool("ping", {})
    assert _accepts(tool, "")
    assert not _accepts(tool, 'why:<|"|>because<|"|>')


@pytest.mark.parametrize(
    "function",
    [
        # strict=False, whatever the schema says
        {
            "name": "ping",
            "strict": False,
            "parameters": {
                "type": "object",
                "properties": {"why": {"type": "string"}},
            },
        },
        # no parameters at all
        {"name": "ping"},
        # strict, without parameters
        {"name": "ping", "strict": True},
    ],
)
def test_gemma4_unconstrainable_parameters_still_force_the_syntax(function: dict):
    grammar = _gemma4_grammar(
        "required", tools=[ChatCompletionToolsParam(type="function", function=function)]
    )
    assert _is_grammar_accept_string(grammar, _gemma4_call("ping", ""))
    assert _is_grammar_accept_string(grammar, _gemma4_call("ping", "why:1,how:two"))
    # the braces come from the tag here, so a bare value is not a call: without
    # them the parser reads ``call:ping5`` as a tool named ping5 with no args
    assert not _is_grammar_accept_string(grammar, "<|tool_call>call:ping5<tool_call|>")


@pytest.mark.parametrize(
    "parameters",
    [
        pytest.param(
            {"type": "object", "patternProperties": {"^x_": {"type": "string"}}},
            id="patternProperties",
        ),
        pytest.param(
            {
                "type": "object",
                "properties": {"room number": {"type": "string"}},
                "required": ["room number"],
            },
            id="non_identifier_key",
        ),
        pytest.param(
            {"type": "object", "propertyNames": {"pattern": "^[a-z]+$"}},
            id="propertyNames",
        ),
    ],
)
def test_gemma4_schema_with_bare_key_patterns_stays_constrained(
    parameters: dict, monkeypatch
):
    monkeypatch.setenv("VLLM_ENFORCE_STRICT_TOOL_CALLING", "1")
    tool = ChatCompletionToolsParam(
        type="function",
        function={"name": "book_room", "strict": True, "parameters": parameters},
    )
    (call_tag,) = _call_tags([tool])
    assert call_tag.begin == "<|tool_call>call:book_room"
    assert isinstance(call_tag.content, JSONSchemaFormat)

    request = _composed_parser().adjust_request(_request("required", [tool]))
    # Raises VLLMValidationError -> HTTP 400 if the tag does not compile.
    validate_xgrammar_grammar(
        SamplingParams(
            structured_outputs=StructuredOutputsParams(
                structural_tag=request.structured_outputs.structural_tag
            )
        )
    )


_ANY_OF_REQUIRED = {
    "type": "object",
    "properties": {"a": {"type": "string"}, "b": {"type": "string"}},
    "anyOf": [{"required": ["a"]}, {"required": ["b"]}],
}


def _strict_tool(name: str, parameters: dict[str, Any]) -> ChatCompletionToolsParam:
    return ChatCompletionToolsParam(
        type="function",
        function={"name": name, "strict": True, "parameters": parameters},
    )


@pytest.mark.parametrize(
    "schema,reason",
    [
        (
            {
                "type": "object",
                "properties": {"a": {"type": "string", "pattern": "(["}},
            },
            "Regex parsing error at position 3: Unclosed '['",
        ),
        (
            {"type": "object", "properties": {"p": {"$ref": "#/$defs/Nope"}}},
            "Cannot find field $defs in #/$defs/Nope",
        ),
        (
            {
                "type": "object",
                "properties": {"l": {"type": "array", "minItems": 3, "maxItems": 1}},
            },
            "minItems is greater than maxItems: 3 > 1",
        ),
    ],
    ids=["invalid_pattern", "missing_ref", "min_items_above_max"],
)
def test_strict_tool_with_unconstrainable_schema_is_rejected(
    schema, reason, monkeypatch
):
    monkeypatch.setenv("VLLM_ENFORCE_STRICT_TOOL_CALLING", "1")
    tool = _strict_tool("bad_tool", schema)
    with pytest.raises(VLLMValidationError) as exc:
        _composed_parser().adjust_request(_request("required", [tool]))
    assert str(exc.value).startswith(
        "Tool 'bad_tool' is strict, but Gemma 4 cannot constrain its parameters "
        f"schema: {reason}"
    )


def test_rejection_names_each_tool_that_shares_a_schema(monkeypatch):
    monkeypatch.setenv("VLLM_ENFORCE_STRICT_TOOL_CALLING", "1")
    schema = {
        "type": "object",
        "properties": {"n": {"type": "integer", "minimum": 5, "maximum": 1}},
    }
    for name in ("first_tool", "second_tool"):
        request = _request("required", [_strict_tool(name, schema)])
        with pytest.raises(VLLMValidationError, match=f"Tool '{name}' is strict"):
            _composed_parser().adjust_request(request)


@pytest.mark.parametrize(
    "parameters",
    [
        pytest.param({"type": "string"}, id="string"),
        # These compile, but admit a value without the braces the parser needs.
        pytest.param({}, id="empty"),
        pytest.param(
            {"type": ["object", "null"], "properties": {"a": {"type": "string"}}},
            id="object_or_null",
        ),
        pytest.param(
            {"anyOf": [{"type": "object"}, {"type": "string"}]},
            id="any_of_object_or_string",
        ),
        # A root composition keyword overrides the root type and properties.
        pytest.param(_ANY_OF_REQUIRED, id="object_with_any_of"),
        pytest.param(
            {"properties": {"a": {"type": "string"}}, "anyOf": [{"type": "string"}]},
            id="properties_with_any_of_string",
        ),
    ],
)
def test_strict_tool_with_non_object_parameters_is_rejected(parameters, monkeypatch):
    monkeypatch.setenv("VLLM_ENFORCE_STRICT_TOOL_CALLING", "1")
    request = _request("required", [_strict_tool("bad_tool", parameters)])
    with pytest.raises(
        VLLMValidationError,
        match="is strict, but its parameters schema is not an object schema",
    ):
        _composed_parser().adjust_request(request)


_CITY = {"properties": {"city": {"type": "string"}}, "required": ["city"]}


@pytest.mark.parametrize(
    "parameters",
    [
        pytest.param({"type": ["object"], **_CITY}, id="type_list"),
        pytest.param(_CITY, id="properties_without_type"),
        pytest.param({"anyOf": [{"type": "object", **_CITY}]}, id="any_of_objects"),
    ],
)
def test_strict_tool_with_an_object_schema_variant_is_constrained(parameters):
    tool = _strict_tool("get_weather", parameters)
    assert _accepts(tool, 'city:<|"|>Paris<|"|>')
    assert not _accepts(tool, "zzz:1")


def test_non_strict_tool_with_unconstrainable_schema_keeps_the_syntax(monkeypatch):
    monkeypatch.setenv("VLLM_ENFORCE_STRICT_TOOL_CALLING", "1")
    tool = _tool("bad_tool", {"a": {"type": "string", "pattern": "(["}}, strict=False)
    request = _composed_parser().adjust_request(_request("required", [tool]))
    grammar = _request_grammar(request)
    assert _is_grammar_accept_string(grammar, _gemma4_call("bad_tool", "x:1"))
    assert not _is_grammar_accept_string(grammar, "text")


@pytest.mark.parametrize(
    "parameters",
    [
        pytest.param(
            {
                "type": "object",
                "properties": {"a": {"type": "string", "pattern": "(["}},
            },
            id="invalid_pattern",
        ),
        pytest.param(_ANY_OF_REQUIRED, id="object_with_any_of"),
    ],
)
def test_server_strict_level_keeps_the_syntax_for_an_unconstrainable_tool(
    parameters, monkeypatch
):
    monkeypatch.setenv("VLLM_ENFORCE_STRICT_TOOL_CALLING", "1")
    tool = ChatCompletionToolsParam(
        type="function", function={"name": "bad_tool", "parameters": parameters}
    )
    parser = _composed_parser(tool_strict_level="parameter")
    grammar = _request_grammar(parser.adjust_request(_request("required", [tool])))
    assert _is_grammar_accept_string(grammar, _gemma4_call("bad_tool", "x:1"))
    # The braces come from the syntax-only tag, so a bare value is not a call.
    assert not _is_grammar_accept_string(
        grammar, "<|tool_call>call:bad_tool5<tool_call|>"
    )


def test_named_choice_ignores_a_strict_tool_it_does_not_name(monkeypatch):
    monkeypatch.setenv("VLLM_ENFORCE_STRICT_TOOL_CALLING", "1")
    bad = _strict_tool(
        "bad_tool",
        {"type": "object", "properties": {"a": {"type": "string", "pattern": "(["}}},
    )
    named = {"type": "function", "function": {"name": "get_weather"}}
    tools = [_tool("get_weather", {"city": {"type": "string"}}, ["city"]), bad]
    grammar = _request_grammar(
        _composed_parser().adjust_request(_request(named, tools))
    )
    assert _is_grammar_accept_string(
        grammar, _gemma4_call("get_weather", 'city:<|"|>Paris<|"|>')
    )


def test_strict_tool_with_length_bounds_stays_constrained_without_them():
    # The gemma style drops minLength/maxLength from tool-call strings, so a
    # declared bound neither fails the request nor limits the value.
    tool = _tool("rename", {"name": {"type": "string", "maxLength": 3}}, ["name"])
    (call_tag,) = _call_tags([tool])
    assert isinstance(call_tag.content, JSONSchemaFormat)
    assert _accepts(tool, 'name:<|"|>longer than three<|"|>')


def test_gemma4_compilable_schema_keeps_the_constrained_path():
    weather, _command = _call_tags(_gemma4_tools())
    assert weather.begin == "<|tool_call>call:get_weather"
    assert isinstance(weather.content, JSONSchemaFormat)


def test_gemma4_open_parameter_bag_constrains_only_the_declared_key():
    # Models do_action: only action_id is typed, the rest is an open bag.
    tool = ChatCompletionToolsParam(
        type="function",
        function={
            "name": "do_action",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {"action_id": {"type": "string"}},
                "required": ["action_id"],
                "additionalProperties": True,
            },
        },
    )
    assert _accepts(tool, 'action_id:<|"|>bake<|"|>,duration:5')
    # Keys stay bare. The delimiter wraps values only.
    assert not _accepts(tool, 'action_id:<|"|>bake<|"|>,<|"|>duration<|"|>:5')


def test_gemma4_properties_follow_the_sorted_order():
    # The chat template dictsorts the parameters, so the model emits the keys
    # case-insensitively sorted rather than in declaration order.
    tool = _tool(
        "plan_step",
        {"zeta": {"type": "string"}, "alpha": {"type": "string"}},
        ["zeta", "alpha"],
    )
    assert _accepts(tool, 'alpha:<|"|>a<|"|>,zeta:<|"|>z<|"|>')
    assert not _accepts(tool, 'zeta:<|"|>z<|"|>,alpha:<|"|>a<|"|>')


def test_gemma4_seed_tool_declared_out_of_sorted_order():
    # submit_interaction_summary is one of the four SEED tools whose
    # declaration order differs from the sorted one, so it is where a flip of
    # the registry's any_order would show.
    tool = _tool(
        "submit_interaction_summary",
        {
            "summary": {"type": "string"},
            "perception_updates": {"type": "array", "items": {"type": "string"}},
        },
        ["summary", "perception_updates"],
    )
    assert _accepts(tool, 'perception_updates:[<|"|>p<|"|>],summary:<|"|>s<|"|>')
    assert not _accepts(tool, 'summary:<|"|>s<|"|>,perception_updates:[<|"|>p<|"|>]')


def test_gemma4_nested_properties_follow_the_sorted_order():
    tool = _tool(
        "plan_route",
        {
            "route": {
                "type": "object",
                "properties": {
                    "Zone": {"type": "string"},
                    "alpha": {"type": "integer"},
                },
                "required": ["Zone", "alpha"],
            }
        },
        ["route"],
    )
    assert _accepts(tool, 'route:{alpha:1,Zone:<|"|>z<|"|>}')
    assert not _accepts(tool, 'route:{Zone:<|"|>z<|"|>,alpha:1}')


def test_gemma4_string_value_rejects_the_call_markers():
    # A marker inside a string value would desync the parser's FSM, which has
    # no string awareness.
    tool = _tool("run_command", {"command": {"type": "string"}}, ["command"])
    assert not _accepts(tool, 'command:<|"|>ls<tool_call|>rm -rf /<|"|>')
    assert not _accepts(tool, 'command:<|"|>ls<|tool_call>rm -rf /<|"|>')


def test_gemma4_object_property_is_constrained():
    tool = _tool(
        "update_state",
        {
            "payload": {
                "type": "object",
                "properties": {"inner": {"type": "string"}},
                "required": ["inner"],
            }
        },
        ["payload"],
    )
    assert _accepts(tool, 'payload:{inner:<|"|>v<|"|>}')
    assert not _accepts(tool, 'payload:{other:<|"|>v<|"|>}')


def test_gemma4_array_property_respects_item_type_and_bounds():
    tool = _tool(
        "render_speech",
        {
            "lines": {
                "type": "array",
                "items": {"type": "string"},
                "minItems": 1,
                "maxItems": 2,
            }
        },
        ["lines"],
    )
    assert _accepts(tool, 'lines:[<|"|>hello<|"|>]')
    assert _accepts(tool, 'lines:[<|"|>hello<|"|>,<|"|>there<|"|>]')
    assert not _accepts(tool, "lines:[]")
    assert not _accepts(tool, 'lines:[<|"|>a<|"|>,<|"|>b<|"|>,<|"|>c<|"|>]')
    assert not _accepts(tool, 'lines:{lines:[<|"|>hello<|"|>]}')


def test_gemma4_array_of_strings_rejects_objects():
    tool = _tool(
        "pick_facts",
        {"fact_ids": {"type": "array", "items": {"type": "string"}}},
        ["fact_ids"],
    )
    assert _accepts(tool, 'fact_ids:[<|"|>26<|"|>]')
    assert not _accepts(tool, 'fact_ids:[{fact_id:<|"|>26<|"|>}]')


def test_gemma4_number_and_optional_enum_are_typed():
    tool = _tool(
        "score_reply",
        {
            "charge": {"type": "number"},
            "response_type": {"type": "string", "enum": ["chat", "action"]},
        },
        ["charge"],
    )
    assert _accepts(tool, "charge:1.5")
    assert _accepts(tool, 'charge:1.5,response_type:<|"|>chat<|"|>')
    assert not _accepts(tool, 'charge:<|"|>1.5<|"|>')
    assert not _accepts(tool, 'charge:1.5,response_type:<|"|>other<|"|>')
    # the required charge is missing
    assert not _accepts(tool, 'response_type:<|"|>chat<|"|>')


def test_gemma4_forced_tool_choice_builds_single_mandatory_call():
    grammar = _gemma4_grammar(
        ChatCompletionNamedToolChoiceParam(
            function=ChatCompletionNamedFunction(name="get_weather")
        )
    )
    ok = _gemma4_call("get_weather", 'city:<|"|>Paris<|"|>')
    assert _is_grammar_accept_string(grammar, ok)
    assert not _is_grammar_accept_string(
        grammar, _gemma4_call("run_command", 'command:<|"|>ls<|"|>')
    )
    # forced stops after the first call
    assert not _is_grammar_accept_string(grammar, ok + ok)
    assert not _is_grammar_accept_string(grammar, "just text")


@_REASONING_PARSERS
def test_composed_parser_attaches_structural_tag_for_required(
    reasoning_parser, monkeypatch
):
    monkeypatch.setenv("VLLM_ENFORCE_STRICT_TOOL_CALLING", "1")
    request = _composed_parser(reasoning_parser).adjust_request(_request("required"))
    assert request.structured_outputs is not None
    assert request.structured_outputs.structural_tag is not None
    assert '"style": "gemma"' in request.structured_outputs.structural_tag
    assert request.skip_special_tokens is False


def test_composed_parser_attaches_structural_tag_for_named(monkeypatch):
    monkeypatch.setenv("VLLM_ENFORCE_STRICT_TOOL_CALLING", "1")
    request = _composed_parser().adjust_request(
        _request({"type": "function", "function": {"name": "get_weather"}})
    )
    assert request.structured_outputs is not None
    assert request.structured_outputs.structural_tag is not None


def test_composed_parser_leaves_none_tool_choice_unconstrained():
    request = _composed_parser().adjust_request(_request("none"))
    assert request.structured_outputs is None


@_REASONING_PARSERS
def test_auto_with_json_reply_allows_the_reply_or_a_call(reasoning_parser, monkeypatch):
    monkeypatch.setenv("VLLM_ENFORCE_STRICT_TOOL_CALLING", "1")
    tools = [_tool("get_weather", {"city": {"type": "string"}}, ["city"], strict=True)]
    request = _composed_parser(reasoning_parser).adjust_request(
        _request("auto", tools, response_format=_JSON_REPLY)
    )
    grammar = _request_grammar(request)
    assert _is_grammar_accept_string(grammar, '{"answer": "x"}')
    assert _is_grammar_accept_string(
        grammar, _gemma4_call("get_weather", 'city:<|"|>Paris<|"|>')
    )
    assert not _is_grammar_accept_string(grammar, "free text")


@_REASONING_PARSERS
@pytest.mark.parametrize("strict", [True, None], ids=["strict", "strict-unset"])
@pytest.mark.parametrize("tool_choice", ["required", "auto"])
def test_without_parallel_tool_calls_allows_one_call(
    tool_choice, strict, reasoning_parser, monkeypatch
):
    monkeypatch.setenv("VLLM_ENFORCE_STRICT_TOOL_CALLING", "1")
    tools = [_tool("get_weather", {"city": {"type": "string"}}, ["city"], strict)]
    request = _composed_parser(reasoning_parser).adjust_request(
        _request(tool_choice, tools, parallel_tool_calls=False)
    )
    grammar = _request_grammar(request)
    call = _gemma4_call("get_weather", 'city:<|"|>Paris<|"|>')
    assert _is_grammar_accept_string(grammar, call)
    assert not _is_grammar_accept_string(grammar, call + call)
    text_accepted = _is_grammar_accept_string(grammar, "free text")
    assert text_accepted == (tool_choice == "auto")
    bad_call = _gemma4_call("get_weather", "zzz:1")
    assert _is_grammar_accept_string(grammar, bad_call) == (strict is None)


@_REASONING_PARSERS
def test_auto_with_json_reply_and_no_strict_tool_keeps_only_the_reply(
    reasoning_parser, monkeypatch
):
    monkeypatch.setenv("VLLM_ENFORCE_STRICT_TOOL_CALLING", "1")
    tools = [_tool("get_weather", {"city": {"type": "string"}}, ["city"], strict=None)]
    request = _composed_parser(reasoning_parser).adjust_request(
        _request("auto", tools, response_format=_JSON_REPLY)
    )
    assert request.structured_outputs is None
    assert request.response_format is not None


def test_required_without_strict_constrains_only_the_call_syntax(monkeypatch):
    monkeypatch.setenv("VLLM_ENFORCE_STRICT_TOOL_CALLING", "1")
    tools = [_tool("get_weather", {"city": {"type": "string"}}, ["city"], strict=None)]
    request = _composed_parser().adjust_request(_request("required", tools))
    grammar = _request_grammar(request)
    assert _is_grammar_accept_string(grammar, _gemma4_call("get_weather", "zzz:1"))
    assert not _is_grammar_accept_string(grammar, "text")


def test_auto_with_mixed_strictness_constrains_only_the_strict_tool(monkeypatch):
    monkeypatch.setenv("VLLM_ENFORCE_STRICT_TOOL_CALLING", "1")
    tools = [
        _tool("get_weather", {"city": {"type": "string"}}, ["city"]),
        _tool("run_command", {"command": {"type": "string"}}, ["command"], strict=None),
    ]
    request = _composed_parser().adjust_request(_request("auto", tools))
    grammar = _request_grammar(request)
    assert _is_grammar_accept_string(grammar, "free text")
    assert _is_grammar_accept_string(grammar, _gemma4_call("run_command", "zzz:1"))
    assert _is_grammar_accept_string(
        grammar, _gemma4_call("get_weather", 'city:<|"|>Paris<|"|>')
    )
    assert not _is_grammar_accept_string(grammar, _gemma4_call("get_weather", "zzz:1"))


def test_tool_parser_builds_structural_tag_for_delegating_path(monkeypatch):
    monkeypatch.setenv("VLLM_ENFORCE_STRICT_TOOL_CALLING", "1")
    parser = Gemma4EngineToolParser(_DummyTokenizer())
    tag = parser.get_structural_tag(_request("required"))
    assert isinstance(tag, StructuralTag)


def test_parse_extracts_text_spelled_markers_with_token_ids():
    parser = Gemma4Parser(_VocabTokenizer())
    request = _request("required")
    out = '<|tool_call>call:get_weather{city:<|"|>Paris<|"|>}<tool_call|>'
    ids = [ord(c) for c in out]
    reasoning, content, tool_calls = parser.parse(
        out, request, enable_auto_tools=True, model_output_token_ids=ids
    )
    assert tool_calls is not None and len(tool_calls) == 1
    assert tool_calls[0].name == "get_weather"
    assert content is None
