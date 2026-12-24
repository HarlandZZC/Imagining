"""Call a configured text model for dialogue generation or content grading."""
import hashlib
from importlib import import_module
import json
import os
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


def _backend(role):
    name = os.environ.get(f'{role}_BACKEND', '').strip()
    if not name:
        endpoint = urlsplit(os.environ.get(f'{role}_ENDPOINT', '').strip())
        if endpoint.scheme not in ('http', 'https') or not endpoint.hostname or endpoint.username is not None:
            raise ValueError(f'Set {role}_ENDPOINT to the full chat completions URL or configure {role}_BACKEND')
        return None
    module = import_module(name)
    if not callable(getattr(module, 'complete', None)):
        raise ValueError(f'{name} must export a callable named complete')
    return module


def author_backend_fingerprint():
    module = _backend('AUTHOR')
    source_path = getattr(module, '__file__', None) if module else __file__
    digest = hashlib.sha256()
    digest.update((module.__name__ if module else 'chat_completions').encode() + b'\0')
    digest.update(os.environ.get('AUTHOR_ENDPOINT', '').encode() + b'\0')
    if source_path:
        with Path(source_path).open('rb') as source:
            digest.update(hashlib.file_digest(source, 'sha256').digest())
    return digest.hexdigest()


def _chat_completion(role, endpoint, messages, model, max_tokens):
    body = json.dumps({'model': model, 'messages': messages, 'max_tokens': max_tokens}).encode()
    request = Request(endpoint, data=body, headers={'Content-Type': 'application/json'})
    key = os.environ.get(f'{role}_API_KEY', '').strip()
    if key:
        request.add_unredirected_header('Authorization', f'Bearer {key}')
    with urlopen(request, timeout=300) as response:
        result = json.load(response)
    try:
        choice = result['choices'][0]
        return {'text': choice['message']['content'], 'complete': choice['finish_reason'] == 'stop'}
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError(f'Unexpected chat completion from the {role.lower()} endpoint') from exc


def _call(role, messages, model, max_tokens):
    if not isinstance(model, str) or not model.strip():
        raise ValueError(f'Supply an explicit model for the {role.lower()} backend')
    module = _backend(role)
    endpoint = os.environ.get(f'{role}_ENDPOINT', '').strip() or None
    if module is None:
        result = _chat_completion(role, endpoint, messages, model, max_tokens)
    else:
        result = module.complete(messages=messages, model=model, max_tokens=max_tokens, endpoint=endpoint)
    if not isinstance(result, dict) or result.get('complete') is not True:
        raise ValueError(f'The {role.lower()} backend returned an incomplete response')
    text = result.get('text')
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f'The {role.lower()} backend returned no text')
    return text


def complete(messages, model, max_tokens):
    return _call('JUDGE', messages, model, max_tokens)


def complete_author(messages, model, max_tokens):
    return _call('AUTHOR', messages, model, max_tokens)
