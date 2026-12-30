"""Build a TINY, randomly initialised Qwen2.5-VL on disk (real architecture, real transformers code path, NO pretrained weights).

Purpose: exercise ``HFLocalVLM`` (class resolution, processor, chat template, image preprocessing, ``generate``, decoding,
unloading) against the INSTALLED transformers version without downloading anything. Its outputs are random tokens and carry no
meaning. This is a loader/plumbing test, not a model test; real-weight behaviour is only tested by scripts/smoke_test_local.py
on a machine that has the weights.

The chat template below follows Qwen's published format (<|im_start|>role ... <|im_end|>, with
<|vision_start|><|image_pad|><|vision_end|> for an image); it was written for this test, not copied from the hub.
"""
from __future__ import annotations

from pathlib import Path

PLUMBING_MARKER = "RANDOM_WEIGHTS_PLUMBING_ONLY.txt"
SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>"]
TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n"
    "{% if m['content'] is string %}{{ m['content'] }}{% else %}{% for c in m['content'] %}"
    "{% if c['type'] == 'image' %}<|vision_start|><|image_pad|><|vision_end|>{% elif c['type'] == 'text' %}{{ c['text'] }}{% endif %}"
    "{% endfor %}{% endif %}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


def build_tiny_qwen25vl(path: Path, seed: int = 0) -> Path:
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import (PreTrainedTokenizerFast, Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration, Qwen2_5_VLProcessor,
                              Qwen2VLImageProcessor, Qwen2VLVideoProcessor)
    torch.manual_seed(seed)
    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    trainer = trainers.BpeTrainer(vocab_size=400, special_tokens=SPECIALS, initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(["a photo of a dog on the grass", "describe this image briefly", "the quick brown fox"] * 20, trainer)
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|im_end|>", pad_token="<|endoftext|>", bos_token=None)
    fast.chat_template = TEMPLATE
    ip = Qwen2VLImageProcessor(min_pixels=28 * 28 * 4, max_pixels=28 * 28 * 64)
    vp = Qwen2VLVideoProcessor()
    proc = Qwen2_5_VLProcessor(image_processor=ip, tokenizer=fast, video_processor=vp, chat_template=TEMPLATE)
    ids = {s: fast.convert_tokens_to_ids(s) for s in SPECIALS}
    cfg = Qwen2_5_VLConfig(
        text_config=dict(vocab_size=len(fast), hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                         num_key_value_heads=2, max_position_embeddings=1024, rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [2, 3, 3]},
                         tie_word_embeddings=False, bos_token_id=ids["<|endoftext|>"], eos_token_id=ids["<|im_end|>"], pad_token_id=ids["<|endoftext|>"]),
        vision_config=dict(depth=2, hidden_size=64, intermediate_size=128, num_heads=4, out_hidden_size=64, patch_size=14,
                           spatial_merge_size=2, temporal_patch_size=2, window_size=56, fullatt_block_indexes=[1], in_channels=3),
        image_token_id=ids["<|image_pad|>"], video_token_id=ids["<|video_pad|>"], vision_start_token_id=ids["<|vision_start|>"],
        vision_end_token_id=ids["<|vision_end|>"], bos_token_id=ids["<|endoftext|>"], eos_token_id=ids["<|im_end|>"], pad_token_id=ids["<|endoftext|>"])
    model = Qwen2_5_VLForConditionalGeneration(cfg)
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(path)
    proc.save_pretrained(path)
    (path / PLUMBING_MARKER).write_text("Random-weight Qwen2.5-VL built by tests/support/tiny_vlm.py. Plumbing tests only; outputs are meaningless.\n")
    return path
