import json

import pytest

from hiervulex.agents.parsing import CONTEXTUAL, VULNERABILITY, contradicts, parse, supervisor_schema, with_trace
from hiervulex.agents.prompts import load_template

TEMPLATES = [(variant, agent) for variant in ("original", "independent", "trace")
             for agent in ("vulnerability_agent", "contextual_agent")]


def read(text, schema=VULNERABILITY):
    return parse(text, schema, 0.5, 0.3)


def test_valid_completion():
    result = read('{"risk_score": 0.91, "confidence": 0.9, "reasoning": "EPSS 0.94"}')
    assert result.values == {"risk_score": 0.91, "confidence": 0.9, "reasoning": "EPSS 0.94"}
    assert not result.malformed and not result.violations


def test_malformed_json_is_repaired():
    result = read("Sure: {'risk_score': 0.7, 'confidence': 0.6, 'reasoning': 'x',")
    assert result.values["risk_score"] == 0.7 and result.repaired


def test_schema_violations_are_clamped_or_imputed():
    result = read('{"risk_score": 1.7, "reasoning": "x"}')
    assert result.values["risk_score"] == 1.0 and result.values["confidence"] == 0.3
    assert result.violations == ["risk_score: out of range", "confidence: missing"]


@pytest.mark.parametrize("text", ["no object", "{}", '{"other": 1}', '{"risk_score": "high"}'])
def test_unusable_completions_are_reported(text):
    assert read(text).values is None


def test_trace_is_validated():
    schema = with_trace(CONTEXTUAL)
    base = {"exposure_score": 0.5, "regression_risk": 0.1, "confidence": 0.5, "reasoning": "x"}
    entry = {"field": "Zone", "value": "dmz_external", "effect": "raises"}
    assert read(json.dumps({"trace": [entry], **base}), schema).values["trace"] == [entry]
    assert "trace: missing or malformed" in read(json.dumps(base), schema).violations


def test_supervisor_choices(cfg):
    schema = supervisor_schema(cfg.params.decision.actions, cfg.taxonomy.control_categories)
    result = read('{"joint_risk": 0.5, "action": "Reboot", "control_type": "x"}', schema)
    assert result.values["action"] is None and "action: not one of the options" in result.violations


def test_semantic_contradiction(params):
    rule = params.agents.consistency_check
    assert contradicts(0.1, "This is a critical flaw.", rule)
    assert contradicts(0.9, "Exploitation is unlikely.", rule)
    assert not contradicts(0.9, "This is a critical flaw.", rule)
    assert not contradicts(0.1, "Critical, but exploitation is unlikely.", rule)


@pytest.mark.parametrize("variant,agent", TEMPLATES)
def test_field_spans_point_at_the_values(cfg, variant, agent):
    template = load_template(cfg, variant, agent)
    values = {name: f"value-of-{name}" for name in template.fields}
    prompt = template.render(values)
    assert {name: prompt.user[a:b] for name, (a, b) in prompt.spans.items()} == values
    with pytest.raises(KeyError):
        template.render({})


def test_only_the_independent_configuration_hides_the_risk_score(cfg):
    assert "r_hat" in load_template(cfg, "original", "contextual_agent").fields
    assert "r_hat" not in load_template(cfg, "independent", "contextual_agent").fields
