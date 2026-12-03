"""The LLM endpoint's key: where it goes, and where it must never appear.

LLM_API_KEY and LLM_API_KEY_HEADER are the key to the endpoint the chat answers
from -- on Plant Reactome, an Azure API Management gateway that reads the key
from an `api-key` header. Review of #329 found two ways it could leak:

- it went to every model `build_llm` made, so the evaluator and the judge, which
  name no endpoint, would have sent the gateway's key to api.openai.com;
- in `default_headers` it sat in plain text in repr(llm) and in the model's
  serialized kwargs, which Chainlit writes into every LLM step in Postgres.
"""

from typing import Any

import pytest
from langchain_core.load import dumpd
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from agent.graph import build_llm, llm_endpoint_credentials
from agent.models import ModelParameters, get_llm

KEY = "gateway-key-0123456789"
PARAMS = ModelParameters(temperature=None, reasoning_effort="medium")


def _sent_headers(llm: ChatOpenAI) -> dict[str, str]:
    """The headers the sync client would send on every request."""
    client: Any = llm.root_client
    return dict(client._client.headers)


def test_the_header_is_sent_but_never_shown() -> None:
    llm = get_llm(
        "openai",
        "gpt-6-luna",
        parameters=PARAMS,
        base_url="https://gateway.example/openai",
        api_key=KEY,
        api_key_header="api-key",
    )
    assert isinstance(llm, ChatOpenAI)
    assert _sent_headers(llm).get("api-key") == KEY
    assert KEY not in repr(llm)
    assert KEY not in str(dumpd(llm))


def test_no_header_named_none_sent() -> None:
    llm = get_llm("openai", "gpt-6-luna", parameters=PARAMS, api_key=KEY)
    assert isinstance(llm, ChatOpenAI)
    assert "api-key" not in _sent_headers(llm)


def test_a_model_built_without_credentials_does_not_get_the_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The evaluator and the judge: no endpoint named, so OPENAI_API_KEY.
    monkeypatch.setenv("LLM_API_KEY", KEY)
    monkeypatch.setenv("LLM_API_KEY_HEADER", "api-key")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    llm = build_llm("openai", "gpt-6-luna", parameters=PARAMS, check=False)
    assert isinstance(llm, ChatOpenAI)
    assert isinstance(llm.openai_api_key, SecretStr)
    assert llm.openai_api_key.get_secret_value() == "openai-key"
    assert "api-key" not in _sent_headers(llm)


def test_a_model_built_for_the_endpoint_gets_its_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_API_KEY", KEY)
    monkeypatch.setenv("LLM_API_KEY_HEADER", "api-key")
    llm = build_llm(
        "openai",
        "gpt-6-luna",
        parameters=PARAMS,
        base_url="https://gateway.example/openai",
        check=False,
        credentials=llm_endpoint_credentials(),
    )
    assert isinstance(llm, ChatOpenAI)
    assert isinstance(llm.openai_api_key, SecretStr)
    assert llm.openai_api_key.get_secret_value() == KEY
    assert _sent_headers(llm).get("api-key") == KEY
    assert KEY not in repr(llm_endpoint_credentials())
