"""Local metric repairs around preserved prompt-optimization source evaluators.

IFEval delegates to verbatim Apache-2.0 Google checkers (see the adjacent
instruction_following_eval/SOURCE.json). HotpotQA answer normalization is a
local implementation of the published answer-EM definition; HoVer is label
accuracy only, not the joint evidence-retrieval HoVer score. No model calls
are made by the pure score helpers.
"""
from functools import partial
from itertools import islice
from numbers import Integral
import re
import string
import time

HOVER_DEV_URL = ('https://raw.githubusercontent.com/hover-nlp/hover/'
                 '39b84697f196308f398a251a7aea9b82ae0f0562/'
                 'data/hover/hover_dev_release_v1.1.json')


def hover_label(value):
    """Exact verdict only; accepting prose containing both labels is ambiguous."""
    if not isinstance(value, str):
        return None
    label = re.sub(r'[ _]+', '_', value.strip().upper())
    return label if label in {'SUPPORTED', 'NOT_SUPPORTED'} else None


def hover_target(value, label_feature=None):
    if isinstance(value, Integral) and not isinstance(value, bool):
        # The preserved YAML's explicit fallback is 0=SUPPORTED, 1=NOT_SUPPORTED.
        # A dataset ClassLabel, if supplied, is the authoritative mapping.
        if label_feature is not None and hasattr(label_feature, 'int2str'):
            value = label_feature.int2str(int(value))
        else:
            value = {0: 'SUPPORTED', 1: 'NOT_SUPPORTED'}.get(int(value))
    label = hover_label(value)
    if label is None:
        raise ValueError('HoVer row has an unknown ground-truth label')
    return label


def hotpot_answer_em(prediction, expected):
    """Case/punctuation/article/whitespace-normalized answer exact match."""
    def normalized(value):
        lower = value.lower().translate(str.maketrans('', '', string.punctuation))
        return ' '.join(re.sub(r'\b(?:a|an|the)\b', ' ', lower).split())
    if not isinstance(prediction, str) or not isinstance(expected, str):
        return False
    return normalized(prediction) == normalized(expected)


def ifeval_strict(example, response):
    """Official prompt-level strict accuracy: every declared instruction passes."""
    from instruction_following_eval import evaluation_lib, instructions_registry
    ids, kwargs = example.get('instruction_id_list'), example.get('kwargs')
    if not isinstance(ids, list) or not ids or not isinstance(kwargs, list) or len(ids) != len(kwargs):
        raise ValueError('IFEval needs nonempty aligned instruction_id_list and kwargs')
    if any(i not in instructions_registry.INSTRUCTION_DICT for i in ids):
        raise ValueError('Unknown IFEval instruction ID')
    if not all(isinstance(k, dict) for k in kwargs):
        raise ValueError('IFEval instruction kwargs must be mappings')
    # Arrow expands kwargs structs with null fields absent from the JSON source.
    clean_kwargs = [{k: v for k, v in values.items() if v is not None} for values in kwargs]
    inp = evaluation_lib.InputExample(key=example.get('key', 0), instruction_id_list=ids,
                                     prompt=example['prompt'], kwargs=clean_kwargs)
    result = evaluation_lib.test_instruction_following_strict(inp, {inp.prompt: response})
    return bool(result.follow_all_instructions)


def evaluate_prompt(source, kind, prompt, dataset, config, num_samples):
    """Retain source formatting/model settings and sample count; repair grading."""
    if not isinstance(num_samples, int) or num_samples <= 0:
        raise ValueError('Sample count must be positive')
    samples = list(islice(iter(dataset), num_samples))
    if not samples:
        raise ValueError('Cannot grade an empty dataset')
    target_field = config['target_field']
    features = getattr(dataset, 'features', {}) or {}
    label_feature = features.get(target_field)
    # Validate data/checker availability before spending any model calls.
    for example in samples:
        if kind == 'ifeval':
            ifeval_strict(example, 'Verifier preflight response.')
        elif kind == 'hover':
            hover_target(example[target_field], label_feature)
        elif not isinstance(example[target_field], str):
            raise ValueError('HotpotQA answer must be a string')
    correct = 0
    for example in samples:
        text = example[config['input_field']]
        if kind == 'ifeval':
            formatted = prompt.format(instruction=text)
        elif kind == 'hover':
            formatted = prompt.format(claim=text)
        else:
            context = example.get('context', {})
            paragraphs = ['Paragraph {} ({}):\n{}\n'.format(i + 1, title, ' '.join(sentences))
                          for i, (title, sentences) in enumerate(zip(context.get('title', []), context.get('sentences', [])))]
            formatted = prompt.format(context='\n'.join(paragraphs).strip(), question=text)
        retries = max(1, int(source.MAX_RETRIES))
        for attempt in range(retries):
            try:
                result = source.test_model.chat.completions.create(
                    model=source.TASK_MODEL_NAME, messages=[{'role': 'user', 'content': formatted}],
                    temperature=0.1, max_tokens=source.MAX_TOKENS)
                break
            except Exception:
                if attempt + 1 == retries:
                    raise
                time.sleep(1)
        choices = getattr(result, 'choices', None)
        response = getattr(getattr(choices[0], 'message', None), 'content', None) if choices else None
        if not isinstance(response, str):
            continue
        if kind == 'ifeval':
            # Do not strip the response: this is the official strict checker.
            correct += ifeval_strict(example, response)
        elif kind == 'hover':
            correct += hover_label(response) == hover_target(example[target_field], label_feature)
        else:
            correct += hotpot_answer_em(response, example[target_field])
    return correct / len(samples), correct, len(samples)


def install_guard(source, kind):
    if kind not in {'ifeval', 'hover', 'hotpotqa'}:
        raise ValueError('Unknown prompt metric repair')
    source.evaluate_prompt = partial(evaluate_prompt, source, kind)
    def load_dataset(config):
        # Explicit intended splits; never silently fall back from validation to train.
        if kind == 'ifeval':
            return source.load_dataset('google/IFEval', split='train', streaming=False)
        if kind == 'hover':
            return source.load_dataset('json', data_files={'validation': HOVER_DEV_URL}, split='validation')
        return source.load_dataset('hotpotqa/hotpot_qa', 'distractor', split='validation', streaming=False)
    source.load_hf_dataset = load_dataset
