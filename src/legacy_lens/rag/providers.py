"""Model factories. Provider SDKs are imported lazily so only the ones in use are required.

Install extras as needed: ``uv sync --extra anthropic`` / ``--extra openai`` / ``--extra google``.
"""

from dataclasses import dataclass
from typing import get_args

from langchain_core.embeddings import DeterministicFakeEmbedding, Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from legacy_lens.config import ChatProvider, Settings

_FAKE_ANSWER = "(fake model) Configure LL_CHAT_PROVIDER for real answers. [1]"


@dataclass(frozen=True, slots=True)
class NodeModel:
    """A chat model plus the name used for usage accounting and pricing."""

    model: BaseChatModel
    name: str


def build_embeddings(settings: Settings) -> Embeddings:
    match settings.embedding_provider:
        case "fake":
            return DeterministicFakeEmbedding(size=settings.embedding_dim)
        case "openai":
            from langchain_openai import OpenAIEmbeddings

            return OpenAIEmbeddings(model=settings.embedding_model, dimensions=settings.embedding_dim)
        case "google":
            from langchain_google_genai import GoogleGenerativeAIEmbeddings

            return GoogleGenerativeAIEmbeddings(model=settings.embedding_model)


def parse_model_spec(spec: str) -> tuple[ChatProvider, str]:
    """``"anthropic:claude-haiku-5-5"`` → ``("anthropic", "claude-haiku-5-5")``."""
    provider, sep, model = spec.partition(":")
    if not sep or not model:
        raise ValueError(f"Model spec must look like 'provider:model', got {spec!r}")
    if provider not in get_args(ChatProvider):
        raise ValueError(f"Unknown provider {provider!r} in {spec!r}")
    return provider, model  # type: ignore[return-value]


def build_chat_model_for(
    provider: ChatProvider, model: str, *, fake_response: str = _FAKE_ANSWER
) -> BaseChatModel:
    match provider:
        case "fake":
            return FakeListChatModel(responses=[fake_response])
        case "anthropic":
            from langchain_anthropic import ChatAnthropic

            return ChatAnthropic(model_name=model, timeout=60, stop=None)
        case "openai":
            from langchain_openai import ChatOpenAI

            return ChatOpenAI(model=model)
        case "google":
            from langchain_google_genai import ChatGoogleGenerativeAI

            return ChatGoogleGenerativeAI(model=model)


def build_chat_model(settings: Settings) -> BaseChatModel:
    return build_chat_model_for(settings.chat_provider, settings.chat_model)


def build_node_model(settings: Settings, spec: str | None, *, fake_response: str) -> NodeModel:
    """Model for one graph node: ``spec`` if given, else the default chat model."""
    if spec:
        provider, name = parse_model_spec(spec)
    else:
        provider, name = settings.chat_provider, settings.chat_model
    return NodeModel(build_chat_model_for(provider, name, fake_response=fake_response), name)
