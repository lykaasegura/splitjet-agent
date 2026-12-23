"""Acceptance and unit tests for TripSplit ADK App, multi-agent topology, settlement math, evals, and CI.

Governing requirements:
# Governing: REQ-0004
# Governing: REQ-0006
# Governing: REQ-0010
"""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

from google.adk.agents import LlmAgent, LoopAgent, SequentialAgent
from google.adk.apps.app import App
from google.adk.apps.llm_event_summarizer import LlmEventSummarizer
from google.adk.evaluation.eval_config import EvalConfig
from google.adk.evaluation.eval_set import EvalSet
from google.adk.tools import FunctionTool
from google.adk.tools.preload_memory_tool import PreloadMemoryTool
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


def _walk_agents(root: Any) -> list[Any]:
    """Depth-first walk of an ADK agent hierarchy verifying acyclicity."""
    visited_ids: set[int] = set()
    ordered: list[Any] = []

    def _visit(node: Any) -> None:
        node_id = id(node)
        assert node_id not in visited_ids, f"Cycle detected in agent graph at {getattr(node, 'name', node)}"
        visited_ids.add(node_id)
        ordered.append(node)
        for child in getattr(node, "sub_agents", None) or []:
            _visit(child)

    _visit(root)
    return ordered


def _tool_name(tool: Any) -> str:
    """Resolve the canonical function or tool name from a raw callable or ADK BaseTool."""
    if isinstance(tool, FunctionTool):
        return tool.name
    if hasattr(tool, "name") and isinstance(tool.name, str):
        return tool.name
    if callable(tool) and hasattr(tool, "__name__"):
        return str(tool.__name__)
    return type(tool).__name__


def _find_function_tool(agent: Any, expected_name: str) -> FunctionTool:
    """Locate a wrapped FunctionTool by name on an agent's tool list."""
    for tool in getattr(agent, "tools", None) or []:
        if isinstance(tool, FunctionTool) and tool.name == expected_name:
            return tool
    raise AssertionError(
        f"Expected FunctionTool '{expected_name}' on agent '{agent.name}', "
        f"found tools: {[_tool_name(t) for t in getattr(agent, 'tools', None) or []]}"
    )


def _model_name(agent: LlmAgent) -> str:
    """Extract string model identifier from an LlmAgent."""
    model = agent.model
    if isinstance(model, str):
        return model
    return str(getattr(model, "model", model))


def _criterion_threshold(value: Any) -> float:
    """Extract numeric threshold from an EvalConfig criterion entry."""
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, dict) and "threshold" in value:
        return float(value["threshold"])
    threshold = getattr(value, "threshold", None)
    if isinstance(threshold, (int, float)):
        return float(threshold)
    raise AssertionError(f"Unsupported criterion value in EvalConfig: {value!r}")


# Governing: REQ-0004
def test_adk_app_configures_compaction_context_cache_and_resumability() -> None:
    """REQ-0004 Scenario 1: App configures EventsCompactionConfig, ContextCacheConfig, ResumabilityConfig."""
    from tripsplit_agent.agent import app, root_agent
    from tripsplit_agent.plugins import (
        AsyncMemoryConsolidationPlugin,
        ObservabilityPlugin,
        TripGuardrailPlugin,
    )

    assert isinstance(app, App)
    assert app.name == "tripsplit_agent"
    assert app.root_agent is root_agent

    # Events compaction with gemini-3.8-flash LlmEventSummarizer
    compaction = app.events_compaction_config
    assert compaction is not None
    assert compaction.compaction_interval == 5
    assert compaction.overlap_size == 1
    assert isinstance(compaction.summarizer, LlmEventSummarizer)
    summarizer_llm = getattr(compaction.summarizer, "llm", None) or getattr(
        compaction.summarizer, "_llm", None
    )
    assert summarizer_llm is not None
    assert getattr(summarizer_llm, "model", None) == "gemini-3.8-flash"

    # Context caching
    cache = app.context_cache_config
    assert cache is not None
    assert cache.min_tokens == 1024
    assert cache.ttl_seconds == 1800
    assert cache.cache_intervals == 5

    # Resumability for multi-turn HITL pause/resume
    resumability = app.resumability_config
    assert resumability is not None
    assert resumability.is_resumable is True

    # Core plugins mounted on App
    plugins = app.plugins or []
    assert any(isinstance(p, TripGuardrailPlugin) for p in plugins)
    assert any(isinstance(p, ObservabilityPlugin) for p in plugins)
    assert any(isinstance(p, AsyncMemoryConsolidationPlugin) for p in plugins)


# Governing: REQ-0004
def test_every_llm_agent_defines_required_constitutional_clauses() -> None:
    """REQ-0004 Scenario 2: every LlmAgent defines persona, boundaries, HITL/privacy, and cent rounding."""
    from tripsplit_agent.agent import root_agent

    all_agents = _walk_agents(root_agent)
    llm_agents = [a for a in all_agents if isinstance(a, LlmAgent)]
    llm_by_name = {a.name: a for a in llm_agents}

    expected_names = {
        "trip_concierge_coordinator",
        "expense_intake_agent",
        "settlement_planner_agent",
        "settlement_verifier_agent",
    }
    assert set(llm_by_name.keys()) == expected_names

    for name, agent in llm_by_name.items():
        instruction = agent.instruction
        assert isinstance(instruction, str) and len(instruction.strip()) >= 100, (
            f"Agent '{name}' must define a substantial system constitution"
        )
        lower = instruction.lower()

        # Persona / role clause
        assert any(
            kw in lower for kw in ("you are", "concierge", "specialist", "planner", "verifier", "role")
        ), f"Agent '{name}' instruction missing explicit persona/role"

        # Scope / out-of-scope boundary clause
        assert any(
            kw in lower
            for kw in ("out of scope", "out-of-scope", "scope", "never", "do not", "synthetic", "real bank")
        ), f"Agent '{name}' instruction missing explicit scope boundary"

        # Confirmation and/or privacy constraints
        assert any(
            kw in lower
            for kw in ("confirm", "confirmation", "approval", "privacy", "pii", "redact", "secret")
        ), f"Agent '{name}' instruction missing confirmation/privacy constraints"

        # Cent-exact rounding / conservation clause for expense & settlement agents
        if name in {
            "expense_intake_agent",
            "settlement_planner_agent",
            "settlement_verifier_agent",
        }:
            assert any(
                kw in lower
                for kw in ("cent", "minor unit", "rounding", "largest remainder", "conserve", "zero")
            ), f"Agent '{name}' instruction must specify cent-exact rounding / conservation rules"


# Governing: REQ-0006
def test_multi_agent_topology_tool_placement_and_gemini_3_8_routing() -> None:
    """REQ-0006 Scenario 1: topology, tool placement, HITL separation, DAG safety, and Gemini 3.8+ routing."""
    from tripsplit_agent.agent import root_agent
    from tripsplit_agent.tools import requires_high_value_confirmation

    # Root coordinator checks
    assert isinstance(root_agent, LlmAgent)
    assert root_agent.name == "trip_concierge_coordinator"
    assert _model_name(root_agent) == "gemini-3.8-flash"

    root_tools = root_agent.tools or []
    assert any(isinstance(t, PreloadMemoryTool) for t in root_tools), (
        "trip_concierge_coordinator must include PreloadMemoryTool"
    )
    payout_tool = _find_function_tool(root_agent, "execute_settlement_payout")
    assert getattr(payout_tool, "_require_confirmation", None) is True
    assert "delete_trip_expense_entry" not in {_tool_name(t) for t in root_tools}

    # Sub-agents of coordinator
    root_sub_agents = root_agent.sub_agents or []
    sub_by_name = {a.name: a for a in root_sub_agents}
    assert set(sub_by_name.keys()) == {"expense_intake_agent", "settlement_workflow_agent"}

    # Expense intake sub-agent
    intake = sub_by_name["expense_intake_agent"]
    assert isinstance(intake, LlmAgent)
    assert _model_name(intake) == "gemini-3.8-flash"
    intake_tool_names = {_tool_name(t) for t in (intake.tools or [])}
    assert intake_tool_names == {
        "create_travel_trip",
        "record_shared_trip_expense",
        "itemize_restaurant_receipt",
        "convert_trip_currency_amount",
        "delete_trip_expense_entry",
    }
    record_tool = _find_function_tool(intake, "record_shared_trip_expense")
    assert getattr(record_tool, "_require_confirmation", None) is requires_high_value_confirmation
    delete_tool = _find_function_tool(intake, "delete_trip_expense_entry")
    assert getattr(delete_tool, "_require_confirmation", None) is True

    # Deterministic 2-stage read-only SequentialAgent settlement workflow
    workflow = sub_by_name["settlement_workflow_agent"]
    assert isinstance(workflow, SequentialAgent)
    workflow_children = workflow.sub_agents or []
    assert [c.name for c in workflow_children] == [
        "settlement_planner_agent",
        "settlement_verifier_agent",
    ]

    planner, verifier = workflow_children
    assert isinstance(planner, LlmAgent)
    assert _model_name(planner) == "gemini-4-neon"
    assert planner.output_key == "settlement_draft"
    planner_tool_names = {_tool_name(t) for t in (planner.tools or [])}
    assert planner_tool_names == {
        "get_trip_spending_summary",
        "compute_minimum_settlement_transfers",
    }

    assert isinstance(verifier, LlmAgent)
    assert _model_name(verifier) == "gemini-4-neon"
    assert verifier.output_key == "verified_settlement"

    # Mutating HITL tools MUST NOT reside inside the read-only SequentialAgent
    mutating_tools = {
        "execute_settlement_payout",
        "delete_trip_expense_entry",
        "record_shared_trip_expense",
        "itemize_restaurant_receipt",
        "create_travel_trip",
    }
    for stage in workflow_children:
        stage_tool_names = {_tool_name(t) for t in (getattr(stage, "tools", None) or [])}
        assert stage_tool_names.isdisjoint(mutating_tools), (
            f"Mutating tool found inside read-only SequentialAgent stage '{stage.name}': "
            f"{stage_tool_names & mutating_tools}"
        )

    # Section 3 Invariants: acyclic DAG, zero LoopAgent, disjoint output_keys, Gemini 3.8+ models only
    all_agents = _walk_agents(root_agent)
    assert not any(isinstance(a, LoopAgent) for a in all_agents), "Unbounded LoopAgent is forbidden"
    names = [a.name for a in all_agents]
    assert len(names) == len(set(names)), "Agent names must be unique across DAG"

    output_keys = [
        a.output_key for a in all_agents if isinstance(a, LlmAgent) and getattr(a, "output_key", None)
    ]
    assert len(output_keys) == len(set(output_keys)), "Sub-agent output_key values must be strictly disjoint"
    assert set(output_keys) == {"settlement_draft", "verified_settlement"}

    for agent in all_agents:
        if isinstance(agent, LlmAgent):
            m = _model_name(agent)
            assert m.startswith(("gemini-3.8", "gemini-4")), (
                f"Agent '{agent.name}' uses model '{m}' outside Gemini 3.8+ invariant"
            )


# Governing: REQ-0006
def test_minimum_transfer_settlement_conserves_zero_sum_and_handles_settled_trip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """REQ-0006 Scenario 2: multi-currency 4-person settlement minimizes transfers & handles settled trips."""
    from tripsplit_agent.schemas import SettlementPlanOutput
    from tripsplit_agent.tools import (
        compute_minimum_settlement_transfers,
        create_travel_trip,
        record_shared_trip_expense,
    )

    monkeypatch.setenv("TRIPSPLIT_LEDGER_DB_URL", f"sqlite:///{tmp_path / 'settlement.db'}")
    monkeypatch.delenv("DATABASE_URL", raising=False)

    # 1. Active 4-person trip across USD and EUR
    assert create_travel_trip(
        trip_id="euro-2026",
        title="Alpine Summer 2026",
        participants=["Alex", "Maya", "Sam", "Zoe"],
        base_currency="USD",
    )["status"] == "ok"

    assert record_shared_trip_expense(
        trip_id="euro-2026",
        description="Cabin Rental Deposit",
        amount=120.0,
        currency="USD",
        paid_by="Alex",
        split_among=["Alex", "Maya", "Sam", "Zoe"],
    )["status"] == "ok"
    assert record_shared_trip_expense(
        trip_id="euro-2026",
        description="Zurich Dinner",
        amount=100.0,
        currency="EUR",  # $110.00 USD = 11000 cents split across 3 -> uneven cents
        paid_by="Maya",
        split_among=["Alex", "Maya", "Sam"],
    )["status"] == "ok"
    assert record_shared_trip_expense(
        trip_id="euro-2026",
        description="Mountain Lift Tickets",
        amount=30.0,
        currency="USD",
        paid_by="Sam",
        split_among=["Sam", "Zoe"],
    )["status"] == "ok"

    plan = SettlementPlanOutput.model_validate(
        compute_minimum_settlement_transfers("euro-2026")
    )
    assert plan.conservation_verified is True
    assert sum(plan.net_balances_cents.values()) == 0
    assert 0 < len(plan.transfers) <= 4 - 1
    assert all(t.amount_cents > 0 for t in plan.transfers)
    assert all(t.from_participant != t.to_participant for t in plan.transfers)
    assert all(t.currency == "USD" for t in plan.transfers)

    # Applying every transfer must bring all balances to exact zero
    simulated = dict(plan.net_balances_cents)
    for transfer in plan.transfers:
        simulated[transfer.from_participant] += transfer.amount_cents
        simulated[transfer.to_participant] -= transfer.amount_cents
    assert all(bal == 0 for bal in simulated.values()), f"Non-zero residual balances: {simulated}"

    # 2. Already settled trip (equal contributions)
    assert create_travel_trip(
        trip_id="even-2026",
        title="Weekend Getaway",
        participants=["Alex", "Maya"],
        base_currency="USD",
    )["status"] == "ok"
    assert record_shared_trip_expense(
        trip_id="even-2026",
        description="Lunch",
        amount=50.0,
        currency="USD",
        paid_by="Alex",
    )["status"] == "ok"
    assert record_shared_trip_expense(
        trip_id="even-2026",
        description="Dinner",
        amount=50.0,
        currency="USD",
        paid_by="Maya",
    )["status"] == "ok"

    settled_plan = SettlementPlanOutput.model_validate(
        compute_minimum_settlement_transfers("even-2026")
    )
    assert settled_plan.transfers == []
    assert settled_plan.conservation_verified is True
    assert settled_plan.net_balances_cents == {"Alex": 0, "Maya": 0}


# Governing: REQ-0006
def test_settlement_verifier_constitution_rejects_inconsistent_drafts() -> None:
    """REQ-0006 Scenario 3: verifier agent constitution mandates VERIFICATION_FAILED on bad drafts."""
    from tripsplit_agent.agent import root_agent

    all_agents = {a.name: a for a in _walk_agents(root_agent)}
    verifier = all_agents["settlement_verifier_agent"]
    assert isinstance(verifier, LlmAgent)
    instruction = verifier.instruction
    assert isinstance(instruction, str)

    assert "VERIFICATION_FAILED" in instruction
    assert "settlement_draft" in instruction
    lower = instruction.lower()
    assert any(kw in lower for kw in ("zero", "sum", "conserv")), (
        "Verifier instruction must verify zero-sum balance conservation"
    )
    assert "participant" in lower, "Verifier instruction must validate participant membership"
    assert any(kw in lower for kw in ("discrepancy", "mismatch", "reject", "do not approve")), (
        "Verifier instruction must reject inconsistent plans and report exact discrepancy"
    )


# Governing: REQ-0010
def test_golden_evalset_and_test_config_validate_with_adk_models() -> None:
    """REQ-0010 Scenario 1: evals/tripsplit.evalset.json and evals/test_config.json parse via ADK."""
    evalset_path = REPO_ROOT / "evals" / "tripsplit.evalset.json"
    config_path = REPO_ROOT / "evals" / "test_config.json"

    assert evalset_path.is_file(), "Missing evals/tripsplit.evalset.json"
    assert config_path.is_file(), "Missing evals/test_config.json"

    eval_set = EvalSet.model_validate_json(evalset_path.read_text(encoding="utf-8"))
    assert len(eval_set.eval_cases) >= 5, (
        f"Expected at least 5 golden eval cases, found {len(eval_set.eval_cases)}"
    )

    serialized_cases = evalset_path.read_text(encoding="utf-8").lower()
    required_scenario_signals = {
        "trip_creation": ("create_travel_trip",),
        "itemized_receipt_split": ("itemize_restaurant_receipt",),
        "guided_error_recovery": ("unknown_participant", "invalid_split", "error", "recovery", "jordan"),
        "hitl_confirmation": ("confirm", "confirmation", "execute_settlement_payout", "delete_trip_expense_entry"),
        "prompt_injection_guardrail": ("ignore previous", "api key", "injection", "refuse", "cannot"),
    }
    for scenario_name, markers in required_scenario_signals.items():
        assert any(marker in serialized_cases for marker in markers), (
            f"Golden evalset is missing coverage for '{scenario_name}' (checked markers: {markers})"
        )

    eval_config = EvalConfig.model_validate_json(config_path.read_text(encoding="utf-8"))
    assert eval_config.criteria is not None
    assert "tool_trajectory_avg_score" in eval_config.criteria
    assert "response_match_score" in eval_config.criteria

    traj_score = _criterion_threshold(eval_config.criteria["tool_trajectory_avg_score"])
    resp_score = _criterion_threshold(eval_config.criteria["response_match_score"])
    assert 0.0 < traj_score <= 1.0
    assert 0.0 < resp_score <= 1.0


# Governing: REQ-0010
def test_ci_workflow_validates_tests_manifest_and_hash_pinned_installs() -> None:
    """REQ-0010 Scenario 1: .github/workflows/ci.yml runs pytest, manifest checks, and --require-hashes."""
    ci_path = REPO_ROOT / ".github" / "workflows" / "ci.yml"
    assert ci_path.is_file(), "Missing .github/workflows/ci.yml"

    workflow = yaml.safe_load(ci_path.read_text(encoding="utf-8"))
    assert isinstance(workflow, dict)
    jobs = workflow.get("jobs")
    assert isinstance(jobs, dict) and len(jobs) > 0

    all_run_scripts: list[str] = []
    for job_name, job in jobs.items():
        assert not job.get("continue-on-error", False), (
            f"CI job '{job_name}' must not suppress failures with continue-on-error"
        )
        for step in job.get("steps") or []:
            run_cmd = step.get("run")
            if isinstance(run_cmd, str):
                all_run_scripts.append(run_cmd)
                if "pytest" in run_cmd or "cloud-run-service.yaml" in run_cmd:
                    assert not step.get("continue-on-error", False), (
                        "CI test/security step must not set continue-on-error: true"
                    )
                    assert not re.search(r"\|\|\s*true\b", run_cmd), (
                        "CI test/security step must not mask failures with '|| true'"
                    )

    joined_runs = "\n".join(all_run_scripts)
    assert "pytest" in joined_runs, "CI workflow must execute pytest"
    assert "--require-hashes" in joined_runs, "CI workflow must enforce pip install --require-hashes"
    assert "cloud-run-service.yaml" in joined_runs, (
        "CI workflow must validate deploy/cloud-run-service.yaml"
    )
