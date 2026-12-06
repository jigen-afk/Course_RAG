"""Regression checks for module boundaries, cost controls and evidence gating."""
import json
import sys
from types import SimpleNamespace

import pytest

import rag
from benchmark import bounded_hits
from course_rag import config, embeddings, generation, retrieval


def test_paths_are_relative_to_project():
    assert config.project_path('resource') == config.ROOT / 'resource'
    assert config.project_path('/tmp/example') == config.project_path('/tmp/example').absolute()


def test_embedding_cache_tracks_model_and_device(monkeypatch):
    loads = []
    def fake_model(name, device):
        loads.append((name, device))
        return object()
    monkeypatch.setitem(sys.modules, 'sentence_transformers', SimpleNamespace(SentenceTransformer=fake_model))
    monkeypatch.delenv('EMBEDDING_MODEL_PATH', raising=False)
    monkeypatch.setenv('EMBEDDING_MODEL', 'model-a')
    monkeypatch.setenv('EMBEDDING_DEVICE', 'cpu')
    embeddings._load_model.cache_clear()
    try:
        assert embeddings.load_model() is embeddings.load_model()
        monkeypatch.setenv('EMBEDDING_MODEL', 'model-b')
        embeddings.load_model()
        monkeypatch.setenv('EMBEDDING_DEVICE', 'mps')
        embeddings.load_model()
        assert loads == [('model-a', 'cpu'), ('model-b', 'cpu'), ('model-b', 'mps')]
    finally:
        embeddings._load_model.cache_clear()


def test_query_threshold_keeps_lower_scoring_definitions():
    hits = [{'id': 'related', 'score': .8}, {'id': 'definition', 'score': .4}]
    assert generation.select_evidence(hits, .7) == hits
    assert generation.select_evidence(hits, .9) == []
    assert generation.select_evidence([], 0) == []


def test_below_threshold_never_calls_api(monkeypatch):
    monkeypatch.setenv('DEEPSEEK_API_KEY', 'test-placeholder')
    result = generation.answer('问题', [{'score': .2}], .5,
                               request=lambda *a: pytest.fail('unexpected API call'))
    assert result['status'] == 'refused'
    assert result['request_attempts'] == 0


def test_billed_invalid_json_usage_is_preserved(monkeypatch):
    monkeypatch.setenv('DEEPSEEK_API_KEY', 'test-placeholder')
    monkeypatch.setenv('ANSWER_REPAIR_ATTEMPTS', '1')
    calls = []
    def request(messages):
        calls.append(1)
        if len(calls) == 1:
            raise generation.JsonResponseError('bad JSON', {'total_tokens': 10})
        return {'status': 'refused', 'reason': '缺少条件'}, {'total_tokens': 20}
    result = generation.answer('问题', [{'id': 'a', 'text': '证据', 'score': 1}], 0, request=request)
    assert result['status'] == 'refused'
    assert result['usage']['total_tokens'] == 30
    assert result['request_attempts'] == 2


def test_repairs_can_be_disabled(monkeypatch):
    monkeypatch.setenv('DEEPSEEK_API_KEY', 'test-placeholder')
    monkeypatch.setenv('ANSWER_REPAIR_ATTEMPTS', '0')
    def request(messages):
        raise generation.JsonResponseError('too long', {'total_tokens': 12})
    result = generation.answer('问题', [{'id': 'a', 'text': '证据', 'score': 1}], 0, request=request)
    assert result['status'] == 'error'
    assert result['usage']['total_tokens'] == 12
    assert result['request_attempts'] == 1


def test_request_caps_explicit_token_limit(monkeypatch):
    captured = {}
    usage = {'total_tokens': 7}
    response = SimpleNamespace(usage=SimpleNamespace(model_dump=lambda: usage),
                               choices=[SimpleNamespace(finish_reason='length', message=SimpleNamespace(content='{}'))])
    class Client:
        def __init__(self, **kwargs):
            captured['client'] = kwargs
            self.chat = SimpleNamespace(completions=self)
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def create(self, **kwargs):
            captured['request'] = kwargs
            return response
    monkeypatch.setitem(sys.modules, 'openai', SimpleNamespace(OpenAI=Client))
    monkeypatch.setenv('MAX_OUTPUT_TOKENS', '128')
    monkeypatch.setenv('MAX_RETRIES', '0')
    with pytest.raises(generation.JsonResponseError) as error:
        generation.json_request([], max_tokens=600)
    assert captured['request']['max_tokens'] == 128
    assert captured['client']['max_retries'] == 0
    assert error.value.usage == usage


def test_long_question_is_rejected_before_api(monkeypatch):
    monkeypatch.setenv('DEEPSEEK_API_KEY', 'test-placeholder')
    result = generation.answer('字' * 4001, [], request=lambda *a: pytest.fail('unexpected API call'))
    assert result['error'] == 'invalid_input'
    assert result['request_attempts'] == 0


@pytest.mark.parametrize('vector_count,dimension', [(2, 3), (1, 4)])
def test_inconsistent_index_requires_rebuild(tmp_path, monkeypatch, vector_count, dimension):
    meta = {'model': 'fake', 'fingerprint': {}, 'chunks': [{'id': 'a'}]}
    (tmp_path / 'metadata.json').write_text(json.dumps(meta))
    monkeypatch.setattr(retrieval, 'fingerprint', lambda resource: {})
    monkeypatch.setattr(retrieval, 'model_name', lambda: 'fake')
    monkeypatch.setattr(retrieval, 'load_model', lambda: SimpleNamespace(get_embedding_dimension=lambda: 3))
    monkeypatch.setitem(sys.modules, 'faiss', SimpleNamespace(
        read_index=lambda path: SimpleNamespace(ntotal=vector_count, d=dimension)))
    with pytest.raises(ValueError, match='重建索引'):
        retrieval.Retriever(tmp_path, tmp_path)


def test_live_context_is_bounded_without_mutation():
    hits = [{'id': str(i), 'text': '字' * 800} for i in range(3)]
    result = bounded_hits(hits)
    assert sum(len(h['text']) for h in result) == 1200
    assert len(result) == 3
    assert len(hits[1]['text']) == 800


def test_citation_parser_does_not_mutate_model_reply():
    reply = {'status': 'answered', 'claims': [{'text': '结论', 'citation_ids': ['a', 'a']}]}
    result = generation.parse_answer(reply, [{'id': 'a', 'sources': []}])
    assert result['claims'][0]['citation_ids'] == ['a']
    assert reply['claims'][0]['citation_ids'] == ['a', 'a']
