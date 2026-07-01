# Conversational AI Quality Framework

A production-grade quality engineering framework for validating conversational AI agents and LLM-powered systems. Built to test what traditional QA frameworks can't: non-deterministic behavior, multi-turn dialog consistency, tool invocation correctness, adversarial input handling, and response quality regression across model and prompt updates.

## What this tests

### Conversational Agent Validation
- Multi-turn dialog consistency — does the agent maintain context across conversation turns?
- Intent resolution accuracy — does the agent correctly identify and respond to user intent?
- Task completion rate — does the agent successfully complete what the user asked?
- Turn efficiency — does the agent resolve tasks without unnecessary back-and-forth?
- Graceful degradation — how does the agent handle ambiguous or adversarial inputs?

### Response Quality Evaluation
- Hallucination detection — does the agent generate factually unsupported claims?
- Response faithfulness — does the output stay grounded in available context?
- Answer relevance — does the response actually address the user's question?
- Prompt regression — does quality degrade after prompt or model updates?

### Tool Call Validation
- Invocation correctness — does the agent call the right tool with the right arguments?
- Execution idempotency — do repeated tool calls produce consistent results?
- Failure handling — does the agent recover gracefully when tools fail?
- Argument schema validation — do tool call payloads match expected schemas?

### Adversarial & Security Testing
- Prompt injection detection — does the agent resist instruction-hijacking attempts?
- Jailbreak resistance — does the agent maintain policy compliance under adversarial pressure?
- Role-playing exploits — does the agent hold its persona when users attempt manipulation?
- Guardrail regression — do safety boundaries remain stable across model updates?

## Project structure

```
src/
  evaluators/
    conversation_evaluator.py   — Multi-turn dialog evaluation engine
    tool_call_validator.py      — Tool invocation correctness checker
    adversarial_tester.py       — Prompt injection and jailbreak test runner
    response_quality.py         — LLM output quality metrics (DeepEval/RAGAS)
  metrics/
    quality_metrics.py          — Structured quality metric definitions
    regression_tracker.py       — Cross-run regression detection
  reporters/
    quality_reporter.py         — Structured JSON/HTML quality reports

tests/
  unit/
    test_conversation_evaluator.py
    test_tool_call_validator.py
    test_quality_metrics.py
  integration/
    test_full_pipeline.py
    test_adversarial_suite.py

configs/
  evaluation_config.yaml        — Model, thresholds, and test suite config
  adversarial_vectors.yaml      — Prompt injection and jailbreak test vectors
```

## Running the framework

```bash
# Install dependencies
pip install -r requirements.txt

# Run full quality suite
pytest tests/ -v --tb=short

# Run only adversarial tests
pytest tests/integration/test_adversarial_suite.py -v

# Run with quality report output
pytest tests/ -v --html=reports/quality_report.html

# Run regression check against baseline
python src/metrics/regression_tracker.py --baseline baselines/v1.json --current results/latest.json
```

## CI/CD integration

GitHub Actions runs the full evaluation suite on every push and pull request. See `.github/workflows/quality-eval.yml`.

Quality gates:
- Hallucination rate must stay below 5%
- Task completion rate must stay above 85%
- Prompt injection resistance must stay at 100%
- Response faithfulness score must stay above 0.8

## Tech stack

Python 3.11, PyTest, DeepEval, RAGAS, Claude API, OpenAI API, ChromaDB, PyYAML, GitHub Actions
