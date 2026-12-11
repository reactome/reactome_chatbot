from dataclasses import dataclass
from typing import Any, Literal

import openai
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpointEmbeddings
from langchain_ollama.chat_models import ChatOllama
from langchain_openai.chat_models.base import ChatOpenAI
from langchain_openai.embeddings import OpenAIEmbeddings
from pydantic import SecretStr

#: Seconds for one embedding request.
EMBEDDING_TIMEOUT_SECONDS = 30.0


@dataclass(frozen=True)
class ModelParameters:
    """What every call to one chat model sends, decided once.

    `None` means the key is left out of the request, so the model uses its own
    default. Decided by `agent.graph.resolve_model_parameters`, from the provider
    and config.yml -- never from the model name.
    """

    temperature: float | None
    reasoning_effort: str | None

    def describe(self) -> str:
        """For the startup log and refusal messages."""
        temperature = "none" if self.temperature is None else str(self.temperature)
        return (
            f"temperature {temperature}, "
            f"reasoning effort {self.reasoning_effort or 'none'}"
        )


def get_embedding(
    provider: (
        Literal[
            "openai",
            "huggingfacehub",
            "huggingfacelocal",
        ]
        | str
    ),
    model: str | None = None,
    *,
    device: str | None = "cpu",
    base_url: str | None = None,
    api_key: str | None = None,
) -> Embeddings:
    if model is None:
        provider, model = provider.split("/", 1)
    if provider == "openai":
        # With a timeout. The client default is none, and embedding calls run
        # in the shared thread pool: a stalled endpoint pinned ~5 workers per
        # question, which no cancellation could free, until every to_thread
        # in the process queued behind them (review, area 3).
        return OpenAIEmbeddings(
            model=model,
            base_url=base_url,
            timeout=EMBEDDING_TIMEOUT_SECONDS,
            # SecretStr, not str: langchain-openai 1.x types api_key as SecretStr,
            # and the wrapper also keeps the key out of repr(), so a future
            # logging of the constructed client cannot write a key to the log.
            api_key=SecretStr(api_key) if api_key else None,
        )
    if provider == "huggingfacehub":
        return HuggingFaceEndpointEmbeddings(model=model)
    if provider == "huggingfacelocal":
        return HuggingFaceEmbeddings(
            model_name=model,
            model_kwargs={"device": device, "trust_remote_code": True},
            encode_kwargs={"batch_size": 12, "normalize_embeddings": False},
        )
    raise ValueError(f"Unknown provider: {provider}")


def _key_header_clients(
    api_key: str | None, api_key_header: str | None
) -> dict[str, Any]:
    """HTTP clients that send the key in `api_key_header` too, or nothing."""
    if not (api_key and api_key_header):
        return {}
    headers = {api_key_header: api_key}
    return {
        "http_client": openai.DefaultHttpxClient(headers=headers),
        "http_async_client": openai.DefaultAsyncHttpxClient(headers=headers),
    }


def get_llm(
    provider: (
        Literal[
            "openai",
            "openai-responses",
            "ollama",
        ]
        | str
    ),
    model: str | None = None,
    *,
    parameters: ModelParameters,
    base_url: str | None = None,
    request_timeout: float | None = None,
    api_key: str | None = None,
    api_key_header: str | None = None,
) -> BaseChatModel:
    """Build a chat model that sends exactly `parameters`.

    Nothing is validated here; that is `agent.graph.resolve_model_parameters`,
    and callers go through `agent.graph.build_llm` rather than calling this.
    `parameters` has no default so that a caller that skips the resolver does
    not type-check.

    A `None` is left out of the request: on langchain-openai 1.x, ChatOpenAI's
    temperature defaults to None and is then omitted, so the model uses its own
    default. (On 0.2.x it was 0.7, and there was no way to send no temperature.)

    `openai` and `openai-responses` are the same endpoint reached through the
    two API shapes -- Chat Completions and Responses. Which one works is decided
    by the endpoint, not by the model: an Azure APIM gateway that publishes only
    `POST /openai/responses` answers `POST /openai/chat/completions` with its own
    `{"statusCode": 404, "message": "Resource not found"}` before the deployment
    name in the body is ever read, so no value of `LLM_MODEL` can fix it. The
    Codex family compounds that -- it is Responses-only by design -- but the
    gateway is the binding constraint, and it is the one that is not visible in
    any error the model would have produced.

    `use_responses_api` needs langchain-openai >= 0.3.9. It is passed as None
    rather than False for the plain provider so that the library's own
    auto-routing (a Responses-only feature forces that API) still applies.
    """
    if model is None:
        provider, model = provider.split("/", 1)
    if provider in ("openai", "openai-responses"):
        return ChatOpenAI(
            model=model,
            temperature=parameters.temperature,
            reasoning_effort=parameters.reasoning_effort,
            base_url=base_url,
            request_timeout=request_timeout,  # type: ignore[call-arg]  # pydantic-generated __init__
            api_key=SecretStr(api_key) if api_key else None,
            use_responses_api=True if provider == "openai-responses" else None,
            # Azure API Management reads its subscription key from an `api-key`
            # header and answers the OpenAI SDK's default `Authorization: Bearer`
            # with 401 "Access denied due to missing subscription key" -- so the
            # key has to travel in the header the gateway looks at, not only the
            # one the SDK prefers. Measured against the endpoint: api-key 200,
            # bearer 401, both 200. An extra header is ignored by the
            # OpenAI-compatible servers that need only the bearer token, so this
            # stays off unless LLM_API_KEY_HEADER names it.
            #
            # On the HTTP clients, not `default_headers`: that is a plain dict
            # field, so the key would be in repr(llm) and in the model's
            # serialized kwargs, which Chainlit writes into every LLM step's
            # settings in Postgres and sends over the socket (it drops only keys
            # ending in `_api_key`). The client fields are excluded from both.
            # The SDK's own client classes keep its timeouts and limits.
            **_key_header_clients(api_key, api_key_header),
        )
    if provider == "ollama":
        return ChatOllama(
            model=model,
            temperature=parameters.temperature,
            base_url=base_url,
            request_timeout=request_timeout,  # type: ignore[call-arg]  # pydantic-generated __init__
        )
    raise ValueError(f"Unknown provider: {provider}")
