"""Exercise the existing Streamlit pages without paid model requests."""
import pytest
from streamlit.testing.v1 import AppTest

import rag


@pytest.mark.parametrize('page', ['课程答疑', '知识库状态', '实验结果'])
def test_existing_pages_load(page, monkeypatch):
    monkeypatch.setenv('DEEPSEEK_API_KEY', '')
    app = AppTest.from_file(str(rag.ROOT / 'app.py')).run(timeout=20)
    app.sidebar.radio[0].set_value(page).run(timeout=20)
    assert not app.exception


@pytest.mark.skipif(not (rag.INDEX / 'metadata.json').exists(), reason='requires a locally built index')
def test_offline_question_and_history_clearing(monkeypatch):
    monkeypatch.setenv('DEEPSEEK_API_KEY', '')
    monkeypatch.setattr(rag, 'json_request', lambda *a, **k: pytest.fail('unexpected paid API request'))
    app = AppTest.from_file(str(rag.ROOT / 'app.py')).run(timeout=20)
    app.text_input[0].set_value('单链表为什么只能单向遍历？')
    next(b for b in app.button if b.label == '查找依据并回答').click().run(timeout=30)
    assert not app.exception
    assert app.session_state['history'][-1]['result']['status'] == 'retrieval_only'
    next(b for b in app.button if b.label == '清空问答记录').click().run(timeout=20)
    assert not app.exception
    assert app.session_state['history'] == []


@pytest.mark.skipif(not (rag.INDEX / 'metadata.json').exists(), reason='requires a locally built index')
def test_visual_question_sends_original_region(monkeypatch):
    import json
    monkeypatch.setenv('DEEPSEEK_API_KEY', 'test-placeholder')
    captured = []
    def request(messages, **kwargs):
        captured.extend(messages)
        payload = json.loads(messages[1]['content'][0]['text'])
        return {'status': 'answered', 'claims': [{'text': '原图答案测试',
            'citation_ids': [payload['evidence'][0]['id']]}]}, {'total_tokens': 1}
    monkeypatch.setattr(rag, 'json_request', request)
    app = AppTest.from_file(str(rag.ROOT / 'app.py')).run(timeout=20)
    app.text_input[0].set_value('0442205864的折叠法竖式答案是什么？')
    app.selectbox[0].set_value('自动')
    next(b for b in app.button if b.label == '查找依据并回答').click().run(timeout=30)
    assert not app.exception
    result = app.session_state['history'][-1]['result']
    assert result['vision']['image_count'] == 1
    source = result['vision']['images'][0]['source']
    assert source['file'] == '第9章_查找.pdf' and source['page'] == 10 and source['region'] == 5
    assert any(p['type'] == 'image_url' for p in captured[1]['content'])
