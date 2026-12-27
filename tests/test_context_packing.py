from copy import deepcopy
import pytest
from context_ingest import pack_request_context, ContextTooLarge


def test_mandatory_question_never_dropped_and_history_not_mutated():
    history = []
    for n in range(8):
        history.extend([{'role':'user','content':f'question {n} ' + 'x'*80}, {'role':'assistant','content':'answer ' + 'y'*80}])
    history.append({'role':'user','content':'Current question'})
    original = deepcopy(history)
    messages, receipt = pack_request_context('persona', history, context_tokens=260, output_tokens=32)
    assert messages[0]['role'] == 'system'
    assert messages[-1]['content'] == 'Current question'
    assert receipt.omitted_turns
    assert len(messages[1:-1]) % 2 == 0
    assert history == original
    assert receipt.estimated_input_tokens <= receipt.input_budget
    assert pack_request_context('persona', history, context_tokens=260, output_tokens=32) == (messages, receipt)


def test_attachment_ranges_are_budgeted_with_question():
    attachment = '[Attached File: sample.txt (1 KB)]\n```text\n' + '🎯'*500 + '\n```'
    active = attachment + '\n\nUser Inquiry:\nExplain the file'
    messages, receipt = pack_request_context('system', [{'role':'user','content':active}], context_tokens=230, output_tokens=30)
    assert messages[-1]['content'].endswith('User Inquiry:\nExplain the file')
    assert receipt.attachment_ranges or receipt.omitted_attachments
    assert receipt.estimated_input_tokens <= receipt.input_budget
    assert 'exact tokenizer counts' in receipt.summary()


def test_oversized_mandatory_content_is_recoverable():
    with pytest.raises(ContextTooLarge, match='Shorten'):
        pack_request_context('x'*500, [{'role':'user','content':'question'}], context_tokens=180, output_tokens=30)
    with pytest.raises(ContextTooLarge, match='Reduce'):
        pack_request_context('system', [{'role':'user','content':'question'}], context_tokens=100, output_tokens=32)


def test_model_and_persona_changes_recompute_without_saved_history_edits():
    history = [{'role':'user','content':'hello'}]
    short = pack_request_context('short', history, model='small', context_tokens=300, output_tokens=32)
    large = pack_request_context('longer persona', history, model='large', context_tokens=500, output_tokens=32)
    assert short[1].model == 'small' and large[1].model == 'large'
    assert short[1].input_budget != large[1].input_budget
    assert history == [{'role':'user','content':'hello'}]


def test_model_metadata_context_length_is_injectable_without_ollama():
    from models import ModelInfo
    info = ModelInfo.from_dict({'name':'local-test', 'details':{'context_length':8192}})
    assert info.context_tokens == 8192
    assert info.to_dict()['context_tokens'] == 8192
