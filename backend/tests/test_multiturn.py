"""The multi-turn evaluation arm.

The most important test here is that the stability metric actually detects
conversation contamination. A regression detector that cannot fail is worse
than none, because it looks like evidence. So one test deliberately injects a
provider that lets history change its answer, and asserts the metric notices.
"""

from __future__ import annotations

import json

import pytest

from app.evaluation.dataset import (
    ConversationTurn,
    load_conversations,
)
from app.evaluation.metrics import ConversationScores
from app.llm.base import LLMProvider, LLMResponse

LEAVE = """\
Annual Leave Policy
All permanent employees are entitled to 25 days of paid annual leave per calendar year.
"""

HEADCOUNT = (
    "employee_id | name | department | role\n\n"
    "employee_id: E-1004; name: Tomas Berg; department: Logistics; role: Operations Analyst"
)


class StableProvider(LLMProvider):
    """Ignores history, as every scoring provider should."""

    name = "stable-stub"
    model = "stub"
    hosted = False

    def complete(self, *, system, user, context_blocks, history=None):
        return LLMResponse(text=f"answer to {user}", provider=self.name, model=self.model)


class ContaminatedProvider(LLMProvider):
    """Lets prior turns change the answer - the bug this metric exists for."""

    name = "contaminated-stub"
    model = "stub"
    hosted = False

    def complete(self, *, system, user, context_blocks, history=None):
        suffix = f" [+{len(history)} prior turns]" if history else ""
        return LLMResponse(
            text=f"answer to {user}{suffix}", provider=self.name, model=self.model
        )


class TestConversationSet:
    def test_ships_a_loadable_set(self):
        conversations = load_conversations()
        assert len(conversations.conversations) >= 5
        assert conversations.turn_count >= 15
        assert conversations.followup_turns >= 4

    def test_contains_both_follow_up_strengths(self):
        """Keyword-only follow-ups flatter the result; referent-only ones do not."""
        conversations = load_conversations()
        assert conversations.followups_of_kind("keyword") >= 2
        assert conversations.followups_of_kind("referent") >= 2

    def test_every_followup_has_a_resolved_form(self):
        for conversation in load_conversations().conversations:
            for index, turn in enumerate(conversation.turns):
                if turn.depends_on_history:
                    assert turn.resolved_question, f"{conversation.id} turn {index}"
                    assert turn.expected_documents, f"{conversation.id} turn {index}"
                    assert index > 0

    def test_rejects_a_first_turn_that_depends_on_history(self, tmp_path):
        bad = tmp_path / "bad.json"
        bad.write_text(
            json.dumps(
                {
                    "name": "bad",
                    "conversations": [
                        {
                            "id": "x",
                            "turns": [
                                {
                                    "question": "And the other one?",
                                    "depends_on_history": True,
                                    "resolved_question": "Which one?",
                                }
                            ],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="turn 0"):
            load_conversations(bad)

    def test_rejects_a_followup_without_a_resolved_form(self, tmp_path):
        bad = tmp_path / "bad.json"
        bad.write_text(
            json.dumps(
                {
                    "name": "bad",
                    "conversations": [
                        {
                            "id": "x",
                            "turns": [
                                {"question": "First"},
                                {"question": "And it?", "depends_on_history": True},
                            ],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="resolved_question"):
            load_conversations(bad)


class TestTurnAdaptation:
    def test_resolved_flag_switches_the_question(self):
        turn = ConversationTurn(
            question="And for directors?",
            resolved_question="What notice must directors give?",
            depends_on_history=True,
            expected_documents=["handbook"],
        )
        assert turn.as_question("t").question == "And for directors?"
        assert turn.as_question("t", resolved=True).question == "What notice must directors give?"

    def test_family_reflects_dependence(self):
        dependent = ConversationTurn(question="q", depends_on_history=True, resolved_question="r")
        independent = ConversationTurn(question="q")
        assert dependent.as_question("t").family == "followup"
        assert independent.as_question("t").family == "self-contained"


class TestConversationScores:
    def test_hard_gap_ignores_easy_follow_ups(self):
        """The combined gap is flattered by keyword follow-ups."""
        scores = ConversationScores(
            followup_mrr=0.70,
            followup_resolved_mrr=1.00,
            keyword_followup_mrr=0.95,
            referent_followup_mrr=0.40,
            referent_resolved_mrr=1.00,
        )
        assert scores.referent_gap == pytest.approx(0.30)
        assert scores.hard_referent_gap == pytest.approx(0.60)
        assert scores.as_dict()["ReferentGap"] == pytest.approx(0.60)


class TestStabilityDetectsContamination:
    """End-to-end: the metric must fail when contamination is reintroduced."""

    def _run(self, db, organization_id, provider, monkeypatch):
        from app.evaluation import runner as runner_module
        from app.evaluation.dataset import (
            Conversation,
            ConversationSet,
            ConversationTurn,
        )
        from app.evaluation.runner import EvaluationRunner
        from app.rag.engine import RAGEngine
        from app.rag.retriever import Retriever

        monkeypatch.setattr(runner_module, "RAGEngine", RAGEngine)
        monkeypatch.setattr("app.rag.engine.get_llm", lambda: provider)

        conversations = ConversationSet(
            name="test",
            conversations=[
                Conversation(
                    id="c1",
                    title="leave then people",
                    turns=[
                        ConversationTurn(
                            question="How many days of annual leave do employees get?",
                            expected_documents=["leave"],
                            answer_contains=["25"],
                        ),
                        ConversationTurn(
                            question="What is employee E-1004's role?",
                            expected_documents=["headcount"],
                            answer_contains=["Operations Analyst"],
                        ),
                    ],
                )
            ],
        )

        from app.evaluation.dataset import load_questions

        runner = EvaluationRunner(
            db,
            organization_id=organization_id,
            question_set=load_questions(),
            conversation_set=conversations,
        )
        return runner.run_conversations(Retriever(), RAGEngine(Retriever()))

    def test_stable_provider_scores_one(self, register, upload_text, db, monkeypatch):
        auth = register("stable-mt@example.com")
        upload_text(auth, "leave.txt", LEAVE)
        upload_text(auth, "headcount.txt", HEADCOUNT)

        scores, outcomes = self._run(
            db, auth["user"]["organization_id"], StableProvider(), monkeypatch
        )
        assert scores["AnswerStable"] == 1.0
        assert any(o.answer_stable is not None for o in outcomes)

    def test_contaminated_provider_is_caught(self, register, upload_text, db, monkeypatch):
        auth = register("dirty-mt@example.com")
        upload_text(auth, "leave.txt", LEAVE)
        upload_text(auth, "headcount.txt", HEADCOUNT)

        scores, _ = self._run(
            db, auth["user"]["organization_id"], ContaminatedProvider(), monkeypatch
        )
        assert scores["AnswerStable"] == 0.0, (
            "stability must drop when prior turns change a self-contained answer"
        )

    def test_first_turn_is_not_scored_for_stability(self, register, upload_text, db, monkeypatch):
        auth = register("firstturn-mt@example.com")
        upload_text(auth, "leave.txt", LEAVE)
        upload_text(auth, "headcount.txt", HEADCOUNT)

        _, outcomes = self._run(
            db, auth["user"]["organization_id"], StableProvider(), monkeypatch
        )
        first = [o for o in outcomes if o.turn_index == 0]
        assert first and all(o.answer_stable is None for o in first), (
            "turn 0 has no history to interfere, so it is its own control"
        )


class TestRealPipelineStaysStable:
    """The shipped providers must keep stability at 1.0."""

    def test_default_stack_is_stable_across_turns(self, register, upload_text, db):
        from app.evaluation.dataset import load_conversations as _load
        from app.evaluation.runner import EvaluationRunner
        from app.rag.engine import RAGEngine
        from app.rag.retriever import Retriever
        from app.evaluation.dataset import (
            Conversation,
            ConversationSet,
            ConversationTurn,
        )
        from app.evaluation.dataset import load_questions

        auth = register("realmt@example.com")
        upload_text(auth, "leave.txt", LEAVE)
        upload_text(auth, "headcount.txt", HEADCOUNT)

        conversations = ConversationSet(
            name="test",
            conversations=[
                Conversation(
                    id="c1",
                    title="topic switch",
                    turns=[
                        ConversationTurn(
                            question="How many days of annual leave do employees get?",
                            expected_documents=["leave"],
                            answer_contains=["25"],
                        ),
                        ConversationTurn(
                            question="What is employee E-1004's role?",
                            expected_documents=["headcount"],
                            answer_contains=["Operations Analyst"],
                        ),
                    ],
                )
            ],
        )
        runner = EvaluationRunner(
            db,
            organization_id=auth["user"]["organization_id"],
            question_set=load_questions(),
            conversation_set=conversations,
        )
        retriever = Retriever()
        scores, _ = runner.run_conversations(retriever, RAGEngine(retriever))
        assert scores["AnswerStable"] == 1.0
        assert scores["CiteStable"] == 1.0
