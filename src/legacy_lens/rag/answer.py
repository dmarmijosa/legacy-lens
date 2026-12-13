"""Answer questions about a codebase from retrieved chunks, citing file:line sources."""

from dataclasses import dataclass

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from legacy_lens.rag.store import ScoredChunk

SYSTEM_PROMPT = """You are a senior engineer explaining a legacy codebase.
Answer ONLY from the numbered code excerpts provided. Cite every claim with the
excerpt number in square brackets, e.g. [2]. If the excerpts do not contain the
answer, say so plainly instead of guessing. Answer in the language of the question."""


@dataclass(frozen=True, slots=True)
class Answer:
    text: str
    sources: list[ScoredChunk]


def format_context(chunks: list[ScoredChunk]) -> str:
    blocks = []
    for i, sc in enumerate(chunks, start=1):
        c = sc.chunk
        header = f"[{i}] {c.location}" + (f" ({c.symbol})" if c.symbol else "")
        blocks.append(f"{header}\n```{c.language}\n{c.content}\n```")
    return "\n\n".join(blocks)


def answer_question(chat: BaseChatModel, question: str, chunks: list[ScoredChunk]) -> Answer:
    if not chunks:
        return Answer("No indexed code matches this question.", [])
    messages = [
        SystemMessage(SYSTEM_PROMPT),
        HumanMessage(f"Code excerpts:\n\n{format_context(chunks)}\n\nQuestion: {question}"),
    ]
    reply = chat.invoke(messages)
    return Answer(text=str(reply.content), sources=chunks)
