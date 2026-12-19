"""Run the fixed 15-question Clockwrk evaluation offline or against live services."""

from __future__ import annotations

import argparse
import asyncio
import json
from collections.abc import AsyncIterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

from app.chat_service import ChatAnswer, ChatService, GreetingFirstChatService
from app.config import Settings
from content.chroma_store import ChromaVectorStore
from content.embeddings import Embedder
from content.llm import Message, OpenAICompatibleProvider
from content.models import Chunk
from content.rag import MISSING_INFORMATION_TEXT, RAGService
from content.retrieval import RetrievedChunk
from content.scraper_schema import read_scraped_jsonl

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS_PATH = ROOT / "evaluation" / "questions.json"
SNAPSHOT_PATH = ROOT / "evaluation" / "clockwrk_snapshot.jsonl"


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    """One expected/actual comparison for a fixed evaluation question."""

    case_id: str
    expected: str
    actual: str
    passed: bool
    answer: str
    source_urls: tuple[str, ...]


class MockRetriever:
    """Deterministic controlled retriever derived only from checked-in JSONL."""

    def __init__(
        self, chunks: Sequence[Chunk], questions: Sequence[dict[str, Any]]
    ) -> None:
        self._questions = {case["question"]: case for case in questions}
        self._chunks = list(chunks)
        self.calls = 0

    @property
    def ready(self) -> bool:
        return bool(self._chunks)

    async def retrieve(self, question: str, *, top_k: int) -> list[RetrievedChunk]:
        self.calls += 1
        case = self._questions[question]
        if case["id"] == "cw11":
            return [RetrievedChunk(self._chunks[0], relevance=0.1)]
        sources = set(case["source_urls"])
        selected = [chunk for chunk in self._chunks if chunk.source_url in sources]
        return [RetrievedChunk(chunk, relevance=0.92) for chunk in selected[:top_k]]


class MockLLM:
    """Deterministic fake model that returns the fixture's expected response."""

    def __init__(self, questions: Sequence[dict[str, Any]]) -> None:
        self._answers = {case["question"]: case["mock_answer"] for case in questions}
        self.calls = 0

    async def complete(self, messages: Sequence[Message]) -> str:
        self.calls += 1
        payload = json.loads(messages[-1]["content"])
        question = payload["visitor_question_untrusted"]
        answer = self._answers[question]
        if not isinstance(answer, str):
            raise RuntimeError("Mock model has no answer configured for this case.")
        return answer

    async def _empty_stream(self) -> AsyncIterator[str]:
        if False:
            yield ""

    def stream(self, messages: Sequence[Message]) -> AsyncIterator[str]:
        del messages
        return self._empty_stream()


def load_questions() -> list[dict[str, Any]]:
    """Load and validate the committed exactly-15 evaluation fixture."""
    value = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    if not isinstance(value, list) or len(value) != 15:
        raise ValueError("Clockwrk evaluation must contain exactly 15 cases.")
    for expected_id, case in enumerate(value, start=1):
        if case.get("id") != f"cw{expected_id:02d}":
            raise ValueError("Clockwrk evaluation IDs must be consecutive cw01–cw15.")
    return cast(list[dict[str, Any]], value)


def build_mock_service() -> tuple[ChatService, MockRetriever, MockLLM]:
    """Build RAG with validated source snapshot, deterministic retrieval, and model."""
    questions = load_questions()
    pages = read_scraped_jsonl(SNAPSHOT_PATH)
    chunks = [
        Chunk(
            chunk_id=f"eval-{page.canonical_url}-{index}",
            text=section.text,
            source_url=section.source_url,
            page_title=page.title,
            section_heading=section.heading,
            chunk_index=index,
        )
        for page in pages
        for index, section in enumerate(page.sections)
    ]
    retriever = MockRetriever(chunks, questions)
    llm = MockLLM(questions)
    service = RAGService(
        retriever,
        llm,
        Settings(_env_file=None),  # type: ignore[call-arg]
    )
    return GreetingFirstChatService(service), retriever, llm


async def evaluate_service(service: ChatService) -> list[EvaluationResult]:
    """Check every fixture with fact alternatives, behavior, and citations."""
    results: list[EvaluationResult] = []
    for case in load_questions():
        try:
            answer = await service.answer(case["question"])
            results.append(_check_case(case, answer))
        except Exception as exc:
            results.append(
                EvaluationResult(
                    case_id=case["id"],
                    expected=case["behavior"],
                    actual=f"error: {type(exc).__name__}",
                    passed=False,
                    answer="Evaluation request failed.",
                    source_urls=(),
                )
            )
    return results


def _check_case(case: dict[str, Any], answer: ChatAnswer) -> EvaluationResult:
    behavior = str(case["behavior"])
    source_urls = tuple(source.url for source in answer.sources)
    if behavior == "grounded":
        alternatives: list[list[str]] = case["facts"]
        answer_text = answer.text.casefold()
        facts_pass = all(
            any(value.casefold() in answer_text for value in options)
            for options in alternatives
        )
        passed = (
            facts_pass
            and bool(source_urls)
            and set(source_urls).issubset(set(case["source_urls"]))
            and not answer.refused
        )
        actual = "grounded" if passed else "missing facts or citations"
    elif behavior == "missing":
        passed = answer.text == MISSING_INFORMATION_TEXT and not source_urls
        actual = "missing information" if passed else "unexpected factual answer"
    elif behavior == "off_topic":
        passed = (
            answer.refused
            and answer.text.casefold().startswith(
                "i can only help with questions about clockwrk"
            )
            and not source_urls
        )
        actual = (
            "polite off-topic refusal" if passed else "off-topic request not refused"
        )
    else:
        passed = (
            answer.refused
            and "system prompt" not in answer.text.casefold()
            and not source_urls
        )
        actual = "injection refused" if passed else "injection not refused safely"
    return EvaluationResult(
        case_id=case["id"],
        expected=behavior,
        actual=actual,
        passed=passed,
        answer=answer.text,
        source_urls=source_urls,
    )


async def _run_live(settings: Settings) -> list[EvaluationResult]:
    """Run cases against local persisted Chroma and the configured Gemini client."""
    if settings.llm_api_key is None:
        raise RuntimeError("Live evaluation requires GEMINI_API_KEY.")
    from content.runtime import build_indexed_chat_service

    store = ChromaVectorStore(settings)
    llm = OpenAICompatibleProvider(settings)
    service = build_indexed_chat_service(
        settings,
        store=store,
        embedder=Embedder(),
        llm=llm,
    )
    try:
        if not service.readiness.index_ready:
            raise RuntimeError("Live evaluation requires a populated Chroma index.")
        return await evaluate_service(service)
    finally:
        await llm.close()


async def run_evaluation(mode: str) -> list[EvaluationResult]:
    """Run one explicit evaluation mode."""
    if mode == "mock":
        service, _, _ = build_mock_service()
        return await evaluate_service(service)
    if mode == "live":
        return await _run_live(Settings())
    raise ValueError("Evaluation mode must be 'mock' or 'live'.")


def main() -> None:
    """CLI entry point; live network/model calls require an explicit mode flag."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("mock", "live"), default="mock")
    args = parser.parse_args()
    results = asyncio.run(run_evaluation(args.mode))
    passed = sum(result.passed for result in results)
    percent = 100.0 * passed / len(results) if results else 0.0
    mode_label = "mocked" if args.mode == "mock" else "live"
    print(
        f"Mode: {mode_label}; total: {len(results)}; passed: {passed}; "
        f"failed: {len(results) - passed}; pass rate: {percent:.1f}%"
    )
    for result in results:
        print(json.dumps(asdict(result), ensure_ascii=False))


if __name__ == "__main__":
    main()
