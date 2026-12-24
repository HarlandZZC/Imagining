"""Load the public Thinker (language model plus the two perceptual encoders)."""
import os

from huggingface_hub import constants as hub
from transformers import AutoConfig, AutoProcessor, Qwen3OmniMoeThinkerForConditionalGeneration


def _local_files_only():
    endpoint = os.environ.get('HF_ENDPOINT', '').strip().rstrip('/')
    if endpoint and endpoint != hub.ENDPOINT.rstrip('/'):
        raise ValueError('Set HF_ENDPOINT before starting the process')
    return not endpoint


def load_processor(checkpoint):
    return AutoProcessor.from_pretrained(checkpoint, local_files_only=_local_files_only())


def load_thinker(checkpoint, **kwargs):
    kwargs['local_files_only'] = _local_files_only() or kwargs.get('local_files_only', False)
    config = AutoConfig.from_pretrained(checkpoint, local_files_only=kwargs['local_files_only'])
    return Qwen3OmniMoeThinkerForConditionalGeneration.from_pretrained(
        checkpoint, config=getattr(config, 'thinker_config', config), **kwargs
    )
