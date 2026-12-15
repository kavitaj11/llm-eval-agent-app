from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import MagicMock

import transformers

from app.agent import LLMEvalAgent
from app.eval_runner import _compute_confidence


def test_harness_and_confidence_never_load_models_at_the_same_time(
    monkeypatch, sample_config, sample_jsonl, tmp_path
):
    harness_loading = Event()
    release_harness = Event()
    confidence_requested = Event()
    confidence_loading = Event()

    harness = MagicMock()
    harness.generate.return_value = harness

    def load_harness(**kwargs):
        harness_loading.set()
        assert release_harness.wait(10)
        return harness

    def load_confidence_pipeline(*args, **kwargs):
        confidence_loading.set()
        return lambda texts: [{"score": 0.9}] * len(texts)

    def score_confidence():
        confidence_requested.set()
        return _compute_confidence(agent.models[0]["name"], str(sample_jsonl))

    monkeypatch.setattr("app.agent.Harness", load_harness)
    monkeypatch.setattr(transformers, "pipeline", load_confidence_pipeline)
    agent = LLMEvalAgent(str(sample_config), str(tmp_path), str(sample_jsonl))

    with ThreadPoolExecutor(max_workers=2) as pool:
        evaluation = pool.submit(agent.run_tests)
        try:
            assert harness_loading.wait(5)
            confidence = pool.submit(score_confidence)
            assert confidence_requested.wait(5)
            assert not confidence_loading.wait(0.5), "model initializers overlapped"
        finally:
            release_harness.set()
        evaluation.result(timeout=5)
        assert confidence.result(timeout=5)["sample_count"] == 6

    assert confidence_loading.is_set()
    harness.run.assert_called_once()
