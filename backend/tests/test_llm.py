import json

import boto3
import httpx
import pytest
from botocore.stub import ANY, Stubber

from claimreview.llm.bedrock import BedrockConverseProvider, supports_forced_tool_choice
from claimreview.llm.cassette import CassetteMiss, RecordingProvider, ReplayProvider
from claimreview.llm.openai_compat import OpenAICompatProvider, to_openai_messages
from claimreview.llm.structured import (
    StructuredOutputError,
    call_structured,
    inline_refs,
    pydantic_tool,
)
from claimreview.llm.tool_loop import Tool, run_tool_loop
from claimreview.llm.types import ConverseRequest, ConverseResponse, LLMError, ToolSpec
from claimreview.schemas import Assessment

from .fakes import ScriptedProvider, assessment_payload, tool_use_response

TOOL = pydantic_tool("record_assessment", "Record the assessment.", Assessment)


def bedrock_client():
    return boto3.client("bedrock-runtime", region_name="us-east-1", aws_access_key_id="x", aws_secret_access_key="x")


def converse_reply(content, stop="tool_use"):
    return {
        "output": {"message": {"role": "assistant", "content": content}},
        "stopReason": stop,
        "usage": {"inputTokens": 812, "outputTokens": 95, "totalTokens": 907},
        "metrics": {"latencyMs": 1200},
    }


def test_inline_refs_has_no_refs_or_titles():
    schema = TOOL.input_schema
    text = json.dumps(schema)
    assert "$ref" not in text and "$defs" not in text
    assert schema["properties"]["personal_expense"]["properties"]["likelihood"]["maximum"] == 1
    assert inline_refs({"$defs": {"A": {"type": "string", "title": "A"}}, "properties": {"a": {"$ref": "#/$defs/A"}}}) == {
        "properties": {"a": {"type": "string"}}
    }


def test_forced_tool_choice_support_table():
    assert supports_forced_tool_choice("us.anthropic.claude-haiku-5-5")
    assert supports_forced_tool_choice("global.anthropic.claude-sonnet-4-6")
    assert not supports_forced_tool_choice("global.anthropic.claude-opus-5-5")
    assert not supports_forced_tool_choice("global.anthropic.claude-sonnet-5-5")


def test_bedrock_forced_tool_structured_output():
    client = bedrock_client()
    provider = BedrockConverseProvider("us.anthropic.claude-haiku-5-5", client=client)
    payload = assessment_payload(personal=0.9)
    with Stubber(client) as stub:
        stub.add_response(
            "converse",
            converse_reply([{"toolUse": {"toolUseId": "tooluse_abc", "name": "record_assessment", "input": payload}}]),
            {
                "modelId": "us.anthropic.claude-haiku-5-5",
                "messages": [{"role": "user", "content": [{"text": "claim here"}]}],
                "system": [{"text": ANY}],
                "inferenceConfig": {"maxTokens": 1024},
                "toolConfig": {
                    "tools": [{"toolSpec": {"name": "record_assessment", "description": "Record the assessment.", "inputSchema": {"json": TOOL.input_schema}}}],
                    "toolChoice": {"tool": {"name": "record_assessment"}},
                },
            },
        )
        result = call_structured(provider, system="You review claims.", user_content=[{"text": "claim here"}], tool=TOOL, model_cls=Assessment)
        stub.assert_no_pending_responses()
    assert result.attempts == 1
    assert result.value.personal_expense.likelihood == 0.9
    assert result.usage["inputTokens"] == 812


def test_bedrock_models_without_forced_choice_get_auto():
    provider = BedrockConverseProvider("global.anthropic.claude-opus-5-5", client=bedrock_client())
    kwargs = provider.build_kwargs(ConverseRequest(system="s", messages=[], tools=[TOOL], tool_choice={"tool": {"name": "record_assessment"}}))
    assert kwargs["toolConfig"]["toolChoice"] == {"auto": {}}


def test_validation_failure_is_sent_back_with_the_tool_use_id_then_retried():
    client = bedrock_client()
    provider = BedrockConverseProvider("us.anthropic.claude-haiku-5-5", client=client)
    bad = assessment_payload(personal=1.7)
    good = assessment_payload(personal=0.8)
    with Stubber(client) as stub:
        stub.add_response("converse", converse_reply([{"toolUse": {"toolUseId": "tu_1", "name": "record_assessment", "input": bad}}]), None)
        stub.add_response("converse", converse_reply([{"toolUse": {"toolUseId": "tu_2", "name": "record_assessment", "input": good}}]), None)
        # Capture what the second call sent.
        sent = []
        client.meta.events.register("provide-client-params.bedrock-runtime.Converse", lambda params, **_: sent.append(params))
        result = call_structured(provider, system="s", user_content=[{"text": "claim"}], tool=TOOL, model_cls=Assessment)
    assert result.attempts == 2
    retry_msgs = sent[1]["messages"]
    assert retry_msgs[1]["role"] == "assistant"
    tool_result = retry_msgs[2]["content"][0]["toolResult"]
    assert tool_result["toolUseId"] == "tu_1"
    assert tool_result["status"] == "error"
    assert "personal_expense.likelihood" in tool_result["content"][0]["text"]


def test_structured_output_gives_up_after_one_retry():
    provider = ScriptedProvider([
        ConverseResponse(stop_reason="end_turn", content=[{"text": "I think it is fine."}]),
        ConverseResponse(stop_reason="end_turn", content=[{"text": "Still fine."}]),
    ])
    with pytest.raises(StructuredOutputError) as exc:
        call_structured(provider, system="s", user_content=[{"text": "c"}], tool=TOOL, model_cls=Assessment)
    assert len(exc.value.errors) == 2
    assert "You did not call record_assessment" in provider.requests[1].messages[2]["content"][-1]["text"]


def test_bedrock_tool_use_loop_with_stubber():
    client = bedrock_client()
    provider = BedrockConverseProvider("global.anthropic.claude-opus-5-5", client=client)
    search = ToolSpec("search_policy", "Search the handbook.", {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]})
    seen = []
    tool = Tool(search, lambda args: seen.append(args) or {"results": [{"id": "lodging-1", "text": "PKR 25,000 per night"}]})
    with Stubber(client) as stub:
        stub.add_response(
            "converse",
            converse_reply([
                {"text": "Let me check the handbook."},
                {"toolUse": {"toolUseId": "tooluse_q1", "name": "search_policy", "input": {"query": "hotel limit"}}},
            ]),
            None,
        )
        stub.add_response(
            "converse",
            converse_reply([{"text": "The hotel limit is PKR 25,000 per night [lodging-1]."}], stop="end_turn"),
            {
                "modelId": "global.anthropic.claude-opus-5-5",
                "system": [{"text": "sys"}],
                "inferenceConfig": {"maxTokens": 1024},
                "toolConfig": ANY,
                "messages": [
                    {"role": "user", "content": [{"text": "What is the hotel limit?"}]},
                    {"role": "assistant", "content": [
                        {"text": "Let me check the handbook."},
                        {"toolUse": {"toolUseId": "tooluse_q1", "name": "search_policy", "input": {"query": "hotel limit"}}},
                    ]},
                    {"role": "user", "content": [{"toolResult": {
                        "toolUseId": "tooluse_q1",
                        "content": [{"json": {"results": [{"id": "lodging-1", "text": "PKR 25,000 per night"}]}}],
                        "status": "success",
                    }}]},
                ],
            },
        )
        result = run_tool_loop(provider, system="sys", messages=[{"role": "user", "content": [{"text": "What is the hotel limit?"}]}], tools=[tool])
        stub.assert_no_pending_responses()
    assert seen == [{"query": "hotel limit"}]
    assert result.turns == 2
    assert result.response.text().endswith("[lodging-1].")


def test_tool_loop_reports_bad_tool_input_as_error_result():
    from pydantic import BaseModel

    class Q(BaseModel):
        query: str

    provider = ScriptedProvider([
        tool_use_response("search_policy", {"q": "typo"}, "t1"),
        ConverseResponse(stop_reason="end_turn", content=[{"text": "done"}]),
    ])
    spec = ToolSpec("search_policy", "d", {"type": "object"})
    result = run_tool_loop(provider, system="s", messages=[{"role": "user", "content": [{"text": "x"}]}], tools=[Tool(spec, lambda a: {}, Q)])
    tr = provider.requests[1].messages[-1]["content"][0]["toolResult"]
    assert tr["status"] == "error" and tr["toolUseId"] == "t1"
    assert result.calls[0].is_error


def test_bedrock_throttling_is_retryable_error():
    client = bedrock_client()
    provider = BedrockConverseProvider("us.anthropic.claude-haiku-5-5", client=client)
    with Stubber(client) as stub:
        stub.add_client_error("converse", service_error_code="ThrottlingException", http_status_code=429)
        with pytest.raises(LLMError) as exc:
            provider.converse(ConverseRequest(system="s", messages=[{"role": "user", "content": [{"text": "x"}]}]))
    assert exc.value.retryable


def test_openai_compat_translation_and_retry():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append(body)
        if len(calls) == 1:
            return httpx.Response(429, headers={"retry-after": "0"}, json={"error": {"message": "slow down"}})
        return httpx.Response(200, json={
            "choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "content": None, "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "record_assessment", "arguments": json.dumps(assessment_payload())}}
            ]}}],
            "usage": {"prompt_tokens": 500, "completion_tokens": 60, "total_tokens": 560},
        })

    http = httpx.Client(transport=httpx.MockTransport(handler))
    provider = OpenAICompatProvider(base_url="https://example.test/v1", model="openai/gpt-oss-120b", api_key="k", reasoning_effort="low", http=http)
    result = call_structured(provider, system="sys", user_content=[{"text": "claim"}], tool=TOOL, model_cls=Assessment)
    assert result.value.vague_purpose.likelihood == 0.05
    sent = calls[-1]
    assert sent["tool_choice"] == {"type": "function", "function": {"name": "record_assessment"}}
    assert sent["reasoning_effort"] == "low"
    assert sent["messages"][0]["role"] == "system"


def test_openai_compat_tool_use_failed_becomes_a_retry():
    responses = [
        httpx.Response(400, json={"error": {"code": "tool_use_failed", "failed_generation": "{bad json"}}),
        httpx.Response(200, json={"choices": [{"finish_reason": "tool_calls", "message": {"content": None, "tool_calls": [
            {"id": "c2", "type": "function", "function": {"name": "record_assessment", "arguments": json.dumps(assessment_payload())}}
        ]}}]}),
    ]
    http = httpx.Client(transport=httpx.MockTransport(lambda r: responses.pop(0)))
    provider = OpenAICompatProvider(base_url="https://example.test/v1", model="m", api_key="k", http=http)
    result = call_structured(provider, system="s", user_content=[{"text": "c"}], tool=TOOL, model_cls=Assessment)
    assert result.attempts == 2


def test_converse_messages_to_openai():
    msgs = to_openai_messages("sys", [
        {"role": "user", "content": [{"text": "q"}]},
        {"role": "assistant", "content": [{"toolUse": {"toolUseId": "t1", "name": "f", "input": {"a": 1}}}]},
        {"role": "user", "content": [{"toolResult": {"toolUseId": "t1", "status": "error", "content": [{"text": "bad"}]}}, {"text": "again"}]},
    ])
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "tool", "user"]
    assert msgs[2]["tool_calls"][0]["function"]["arguments"] == '{"a": 1}'
    assert msgs[3] == {"role": "tool", "tool_call_id": "t1", "content": "ERROR: bad"}


def test_cassette_records_then_replays_and_misses_on_prompt_change(tmp_path):
    path = tmp_path / "c.jsonl"
    live = ScriptedProvider([tool_use_response("record_assessment", assessment_payload(personal=0.6))])
    rec = RecordingProvider(live, path)
    first = call_structured(rec, system="v1 prompt", user_content=[{"text": "c"}], tool=TOOL, model_cls=Assessment)

    replay = ReplayProvider(path)
    again = call_structured(replay, system="v1 prompt", user_content=[{"text": "c"}], tool=TOOL, model_cls=Assessment)
    assert again.value == first.value
    assert replay.model == "scripted-model"

    with pytest.raises(CassetteMiss):
        call_structured(replay, system="v2 prompt", user_content=[{"text": "c"}], tool=TOOL, model_cls=Assessment)


def test_missing_aws_credentials_is_an_llm_error(monkeypatch):
    from botocore.exceptions import NoCredentialsError

    client = bedrock_client()
    provider = BedrockConverseProvider("us.anthropic.claude-haiku-5-5", client=client)

    def no_creds(**_):
        raise NoCredentialsError()

    monkeypatch.setattr(client, "converse", no_creds)
    with pytest.raises(LLMError) as exc:
        provider.converse(ConverseRequest(system="s", messages=[{"role": "user", "content": [{"text": "x"}]}]))
    assert not exc.value.retryable
