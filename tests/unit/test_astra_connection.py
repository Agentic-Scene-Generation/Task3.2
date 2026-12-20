"""The default deployment and one-shot probe use the actual SDK offline."""

import json

import httpx
import pytest

from scenesmith.scene_expert.astra import check_connection as probe
from scenesmith.scene_expert.astra.campaign_budget import Campaign
from scenesmith.scene_expert.astra.responses_wire import MODEL


def test_default_deployment_and_campaign_schema():
    assert MODEL == "gpt-6.3-astra"
    assert Campaign.model_fields["model"].annotation.__args__ == (MODEL,)


def test_existing_receipt_stops_before_request(tmp_path, monkeypatch):
    receipt = tmp_path / "receipt.json"
    receipt.write_text("{}")
    monkeypatch.setattr("sys.argv", ["probe", "--receipt", str(receipt)])
    monkeypatch.setattr(probe, "check", lambda _: pytest.fail("unexpected request"))
    with pytest.raises(SystemExit) as error:
        probe.main()
    assert error.value.code == 2


def test_sdk_probe_uses_responses_and_omits_opaque_state(monkeypatch):
    calls = []
    client_type = httpx.Client

    def serve(request):
        calls.append(request)
        body = json.loads(request.content)
        assert str(request.url) == probe.BASE + "/responses"
        assert body["model"] == MODEL and body["store"] is False
        return httpx.Response(200, headers={"x-request-id": "test-request"}, json=dict(
            id="resp_test", object="response", created_at=0, model=MODEL,
            status="completed", output=[dict(type="message", role="assistant",
                id="msg_test", status="completed", content=[dict(type="output_text",
                text="Paris.", annotations=[])]), dict(type="reasoning", id="rs_test",
                summary=[], encrypted_content="opaque-test-state")],
            usage=dict(input_tokens=19, output_tokens=11, total_tokens=30,
                       input_tokens_details=dict(cached_tokens=0))))

    monkeypatch.setattr(probe, "BASE", "https://example.invalid/openai/v1")
    class OfflineClient(client_type):
        def __init__(self, **kw):
            super().__init__(transport=httpx.MockTransport(serve), **kw)

    monkeypatch.setattr(httpx, "Client", OfflineClient)
    result = probe.check("test-key")
    assert len(calls) == 1
    assert result["answer"] == "Paris." and result["total_tokens"] == 30
    assert result["request_id"] == "test-request"
    assert "opaque-test-state" not in json.dumps(result)


def test_sdk_probe_does_not_retry_server_error(monkeypatch):
    calls = []
    client_type = httpx.Client

    def serve(request):
        calls.append(request)
        return httpx.Response(503, json={"error": {"message": "test unavailable"}})

    monkeypatch.setattr(probe, "BASE", "https://example.invalid/openai/v1")
    class OfflineClient(client_type):
        def __init__(self, **kw):
            super().__init__(transport=httpx.MockTransport(serve), **kw)

    monkeypatch.setattr(httpx, "Client", OfflineClient)
    with pytest.raises(Exception) as error:
        probe.check("test-key")
    assert error.value.status_code == 503
    assert len(calls) == 1
