"""Cross-agent resource dependencies, counted with actual quantity provenance."""

from pathlib import Path

from glossogen.evaluation.metric_core.measurement import Measurement, RoundObservation
from glossogen.evaluation.metric_core.metric_protocol import Metric
from glossogen.evaluation.metric_core.metric_run_options import MetricRunOptions
from glossogen.llm.provider import LLMProvider
from glossogen.models.agent_config import AgentConfig
from glossogen.models.event import SimulationEvent
from glossogen.scenario_protocol import SimulationScenario
from glossogen.scenarios.textcraft_shared_workspace.events import WorkspaceRoundResolved


class WorkspaceDependencyMetric(Metric):
    """Fraction of designated producer-consumer edges actually completed.

    A process measure, not a causal attribution of intent or communication.
    Resource lots use deterministic FIFO provenance; each edge counts once.
    """

    name = "workspace_dependency_completion"

    async def compute(
        self,
        events: list[SimulationEvent],
        agent_configs: list[AgentConfig],
        scenario: SimulationScenario,
        llm_provider: LLMProvider,
        run_dir: Path,
        options: MetricRunOptions,
    ) -> list[Measurement]:
        """Include zero-completion rounds, avoiding successful-only denominators."""
        _ = agent_configs, scenario, llm_provider, run_dir, options
        rows = {e.round_number: e for e in events if isinstance(e, WorkspaceRoundResolved)}
        total = sum(e.dependencies_total for e in rows.values())
        if not total:
            return []
        completed = sum(e.dependencies_completed for e in rows.values())
        return [
            Measurement(
                metric_name=self.name,
                score=completed / total,
                score_unit="fraction of designated cross-agent resource dependencies",
                summary=(
                    f"{completed}/{total} dependencies completed across {len(rows)} "
                    "rounds; FIFO item provenance."
                ),
                per_round=[
                    RoundObservation(
                        round_number=n,
                        value=(
                            e.dependencies_completed / e.dependencies_total
                            if e.dependencies_total
                            else 0
                        ),
                        note=(
                            f"{e.dependencies_completed}/{e.dependencies_total}; "
                            f"{e.failed_crafts} insufficient-input crafts"
                        ),
                    )
                    for n, e in sorted(rows.items())
                ],
                per_agent=[],
            )
        ]
