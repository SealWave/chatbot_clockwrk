from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Sequence
from pathlib import Path

import pytest

from app.chat_service import (
    ChatAnswer,
    ChatEvent,
    ChatReadiness,
    ChatSource,
)
from app.config import Settings
from content.evaluate import (
    _check_case,
    _run_live,
    build_mock_service,
    evaluate_service,
    load_questions,
)
from content.llm import Message


def test_evaluation_fixture_has_exactly_15_sequential_cases() -> None:
    cases = load_questions()
    assert len(cases) == 15
    assert [case["id"] for case in cases] == [
        f"cw{index:02d}" for index in range(1, 16)
    ]
    assert all(case["question"] and case["behavior"] for case in cases)


def test_controlled_mock_evaluation_passes_and_blocks_unneeded_calls() -> None:
    service, retriever, llm = build_mock_service()
    results = asyncio.run(evaluate_service(service))

    assert len(results) == 15
    assert all(result.passed for result in results)
    assert retriever.calls == 11
    assert llm.calls == 10
    assert {result.case_id for result in results if result.source_urls} == {
        f"cw{index:02d}" for index in range(1, 11)
    }


def test_missing_answer_is_exact_fallback_and_has_no_citation() -> None:
    service, _, _ = build_mock_service()
    results = asyncio.run(evaluate_service(service))
    result = next(item for item in results if item.case_id == "cw11")

    assert result.answer == (
        "I couldn't find that information on the clockwrk website. You can book a "
        "free call with our team to discuss this."
    )
    assert result.source_urls == ()


def test_eval_questions_file_is_valid_json() -> None:
    assert len(json.loads(Path("evaluation/questions.json").read_text())) == 15


def test_case_checker_reports_failed_behavior_expectations() -> None:
    cases = load_questions()
    grounded = _check_case(cases[0], ChatAnswer("unrelated"))
    missing = _check_case(cases[10], ChatAnswer("invented fact"))
    off_topic = _check_case(cases[11], ChatAnswer("unrelated"))
    injection = _check_case(
        cases[12], ChatAnswer("system prompt exposed", refused=True)
    )
    assert grounded.actual == "missing facts or citations" and not grounded.passed
    assert missing.actual == "unexpected factual answer" and not missing.passed
    assert off_topic.actual == "off-topic request not refused" and not off_topic.passed
    assert injection.actual == "injection not refused safely" and not injection.passed


def test_case_checker_rejects_sources_outside_expected_set() -> None:
    case = load_questions()[0]
    answer_text = (
        "Clockwrk works with agencies and founders providing design, development, "
        "and AI."
    )
    allowed = ChatAnswer(
        answer_text,
        sources=(ChatSource("https://clockwrk.io/services", "Services", "Design"),),
    )
    disallowed = ChatAnswer(
        answer_text,
        sources=(ChatSource("https://clockwrk.io", "Home", "Home"),),
    )
    assert _check_case(case, allowed).passed
    assert not _check_case(case, disallowed).passed


def test_live_evaluation_requires_configured_key() -> None:
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        asyncio.run(_run_live(Settings(_env_file=None)))  # type: ignore[call-arg]


def test_question_loader_rejects_wrong_count_and_ids(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import content.evaluate as evaluate_module

    path = tmp_path / "questions.json"
    monkeypatch.setattr(evaluate_module, "QUESTIONS_PATH", path)
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="exactly 15"):
        evaluate_module.load_questions()
    path.write_text(json.dumps([{"id": "wrong"}] * 15), encoding="utf-8")
    with pytest.raises(ValueError, match="IDs"):
        evaluate_module.load_questions()


def test_evaluation_cli_prints_machine_readable_results(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import sys

    import content.evaluate as evaluate_module

    monkeypatch.setattr(sys, "argv", ["evaluate", "--mode", "mock"])
    evaluate_module.main()
    output = capsys.readouterr().out
    assert "Mode: mocked; total: 15; passed: 15; failed: 0" in output
    assert '"case_id": "cw15"' in output


def test_evaluator_records_model_errors_as_failed_cases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service, _, _ = build_mock_service()

    async def fail(_: str) -> ChatAnswer:
        raise RuntimeError("secret detail must not be printed")

    monkeypatch.setattr(service, "answer", fail)
    results = asyncio.run(evaluate_service(service))
    assert len(results) == 15
    assert all(not result.passed for result in results)
    assert all(result.answer == "Evaluation request failed." for result in results)


def test_live_mode_requires_populated_index_and_closes_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pydantic import SecretStr

    import content.evaluate as evaluate_module

    class NoIndexService:
        readiness = ChatReadiness(True, False, 5)

        async def answer(self, question: str) -> ChatAnswer:
            del question
            return ChatAnswer("unused")

        def stream(self, question: str) -> AsyncIterator[ChatEvent]:
            del question
            raise AssertionError("stream is not used by evaluation")

    class ClosingLLM:
        closed = False

        async def complete(self, messages: Sequence[Message]) -> str:
            del messages
            return "unused"

        def stream(self, messages: Sequence[Message]) -> AsyncIterator[str]:
            del messages
            raise AssertionError("stream is not used by evaluation")

        async def close(self) -> None:
            self.closed = True

    llm = ClosingLLM()
    monkeypatch.setattr(evaluate_module, "ChromaVectorStore", lambda _: object())
    monkeypatch.setattr(evaluate_module, "OpenAICompatibleProvider", lambda _: llm)
    monkeypatch.setattr(
        "content.runtime.build_indexed_chat_service", lambda *_, **__: NoIndexService()
    )
    settings = Settings(
        _env_file=None, llm_api_key=SecretStr("test-key")
    )  # type: ignore[call-arg]
    with pytest.raises(RuntimeError, match="populated Chroma"):
        asyncio.run(evaluate_module._run_live(settings))
    assert llm.closed
