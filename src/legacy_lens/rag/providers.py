"""Model factories. Provider SDKs are imported lazily so only the ones in use are required.

Install extras as needed: ``uv sync --extra anthropic`` / ``--extra openai`` / ``--extra google``.
"""

from langchain_core.embeddings import DeterministicFakeEmbedding, Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from legacy_lens.config import Settings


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


def build_chat_model(settings: Settings) -> BaseChatModel:
    match settings.chat_provider:
        case "fake":
            return FakeListChatModel(
                responses=["(fake model) Configure LL_CHAT_PROVIDER for real answers. [1]"]
            )
        case "anthropic":
            from langchain_anthropic import ChatAnthropic

            return ChatAnthropic(model_name=settings.chat_model, timeout=60, stop=None)
        case "openai":
            from langchain_openai import ChatOpenAI

            return ChatOpenAI(model=settings.chat_model)
        case "google":
            from langchain_google_genai import ChatGoogleGenerativeAI

            return ChatGoogleGenerativeAI(model=settings.chat_model)
