"""An LLM-based agent: template, model, schema and failure handling."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from .backends import ModelSpec
from .cache import CachedGenerator
from .parsing import (CONTEXTUAL, SINGLE, VULNERABILITY, FailureStatistics, Schema, contradicts,
                      low_confidence_default, parse, supervisor_schema, with_trace)
from .prompts import Prompt, PromptTemplate, load_template


@dataclass
class AgentOutput:
    values: dict[str, Any]
    text: str
    tokens: int
    review: bool                     # low-confidence default was imputed, a human has to look
    contradiction: bool              # score and reasoning disagree


class Agent:
    def __init__(self, name: str, template: PromptTemplate, spec: ModelSpec, schema: Schema,
                 generator: CachedGenerator, params, statistics: FailureStatistics | None = None) -> None:
        self.name, self.template, self.spec, self.schema = name, template, spec, schema
        self.generator, self.params = generator, params
        self.statistics = statistics or FailureStatistics()

    def prompts(self, values: Sequence[Mapping[str, str]]) -> list[Prompt]:
        return [self.template.render(v) for v in values]

    def run(self, values: Sequence[Mapping[str, str]]) -> list[AgentOutput]:
        return self.complete(self.prompts(values))

    def complete(self, prompts: Sequence[Prompt]) -> list[AgentOutput]:
        settings = self.params.agents
        defaults = settings.default_score, settings.default_confidence
        completions = self.generator.generate(self.spec, prompts)
        parsed = [parse(p.prefix + c.text, self.schema, *defaults) for p, c in zip(prompts, completions)]

        failed = [i for i, p in enumerate(parsed) if p.values is None]
        retried = [replace(prompts[i], user=f"{prompts[i].user}\n\n{settings.retry_instruction}") for i in failed]
        second = self.generator.generate(self.spec, retried) if retried else []
        for i, prompt, completion in zip(failed, retried, second):
            parsed[i] = parse(prompt.prefix + completion.text, self.schema, *defaults)
            completions[i] = completion

        outputs = []
        retried_rows = set(failed)
        for i, (result, completion) in enumerate(zip(parsed, completions)):
            lost = result.values is None
            values = low_confidence_default(self.schema, *defaults) if lost else result.values
            imputed = any(v.endswith("missing") for v in result.violations)
            contradiction = bool(self.schema.scores and values.get("reasoning")) and contradicts(
                values[self.schema.scores[0]], values["reasoning"], settings.consistency_check)
            self.statistics.add(self.name, malformed=result.malformed or i in retried_rows,
                                retried=i in retried_rows, unrecovered=lost,
                                schema_violation=bool(result.violations), contradiction=contradiction)
            outputs.append(AgentOutput(values, completion.text, completion.tokens, lost or imputed, contradiction))
        return outputs


def adapter_directory(cfg, agent: str, variant: str, model: str | None = None) -> Path:
    """Adapter of an agent; `agent` is given without the suffix `_agent`."""
    default = cfg.params.agents.supervisor_model if agent == "supervisor" else cfg.params.agents.task_model
    return cfg.work("adapters", model or default, f"{agent}_agent-{variant}")


class AgentFactory:
    """Creates the agents of one configuration on a shared backend and completion store."""

    def __init__(self, cfg, generator: CachedGenerator) -> None:
        self.cfg, self.generator = cfg, generator
        self.statistics = FailureStatistics()
        self._examples: dict[str, str] = {}

    def adapter(self, model: str, agent: str, variant: str) -> str:
        return str(adapter_directory(self.cfg, agent.removesuffix("_agent"), variant, model))

    def _make(self, agent: str, template: PromptTemplate, schema: Schema, model: str, variant: str,
              tuned: bool) -> Agent:
        spec = ModelSpec(self.cfg.model(model), self.adapter(model, agent, variant) if tuned else None)
        return Agent(agent, template, spec, schema, self.generator, self.cfg.params, self.statistics)

    def vulnerability(self, variant: str | None = None, model: str | None = None, tuned: bool = True,
                      template: PromptTemplate | None = None) -> Agent:
        variant = variant or self.cfg.params.agents.variant
        schema = with_trace(VULNERABILITY) if variant == "trace" else VULNERABILITY
        # the independent configuration only changes the Contextual Awareness Agent
        weights = "original" if variant == "independent" else variant
        return self._make("vulnerability_agent", template or self.template("vulnerability_agent", variant),
                          schema, model or self.cfg.params.agents.task_model, weights, tuned)

    def contextual(self, variant: str | None = None, model: str | None = None, tuned: bool = True,
                   template: PromptTemplate | None = None) -> Agent:
        variant = variant or self.cfg.params.agents.variant
        schema = with_trace(CONTEXTUAL) if variant == "trace" else CONTEXTUAL
        return self._make("contextual_agent", template or self.template("contextual_agent", variant),
                          schema, model or self.cfg.params.agents.task_model, variant, tuned)

    def single(self, model: str | None = None, tuned: bool = True) -> Agent:
        return self._make("single_agent", load_template(self.cfg, "single_agent", "single_agent"), SINGLE,
                          model or self.cfg.params.agents.task_model, "original", tuned)

    def supervisor(self, tuned: bool = True) -> Agent:
        schema = supervisor_schema(self.cfg.params.decision.actions, self.cfg.taxonomy.control_categories)
        return self._make("supervisor_agent", load_template(self.cfg, "original", "supervisor_agent"),
                          schema, self.cfg.params.agents.supervisor_model, "original", tuned)

    def template(self, agent: str, variant: str) -> PromptTemplate:
        """Template of a variant; the worked examples of the revised prompts are filled in."""
        template = load_template(self.cfg, variant, agent)
        if "examples" in template.fields:
            if agent not in self._examples:
                from ..training.examples import worked_examples
                self._examples[agent] = worked_examples(self.cfg, agent)
            template.body = template.body.replace("{examples}", self._examples[agent])
            template.fields.remove("examples")
        return template
