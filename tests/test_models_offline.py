"""API-compatibility tests for the REAL model wrappers, without any download.

Tiny, randomly initialised BLIP / CLIP / ViT-GPT2 networks are built from configs and
paired with toy local tokenizers. Their outputs are meaningless (random weights), but
running them exercises exactly the code paths used with the pretrained checkpoints
(`BlipCaptioner`, `VitGpt2Captioner`, `ClipScorer`, `ClipTextEmbedder`) against the
installed `transformers` / `torch` versions - catching API drift such as the
`get_*_features` return-type change between transformers 4.x and 5.x.

These tests say nothing about caption quality.
"""
from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from config import AppConfig, CaptionConfig  # noqa: E402
from src.caption_generator import BlipCaptioner, ModelLoadError, VitGpt2Captioner  # noqa: E402
from src.pipeline import CaptioningPipeline  # noqa: E402
from src.reliability_analyzer import ClipScorer, ClipTextEmbedder  # noqa: E402

FAST = CaptionConfig(num_beams=2, max_new_tokens=5)


def _bytes_to_unicode() -> dict:
    """GPT-2 byte<->unicode table (needed to write a toy byte-level BPE vocabulary)."""
    bs = (list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1))
          + list(range(ord("®"), ord("ÿ") + 1)))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


def _write_bpe(dirpath, eow: bool, specials) -> dict:
    vocab = {}
    for ch in _bytes_to_unicode().values():
        vocab[ch] = len(vocab)
    if eow:
        for ch in _bytes_to_unicode().values():
            vocab[ch + "</w>"] = len(vocab)
    for s in specials:
        vocab[s] = len(vocab)
    (dirpath / "vocab.json").write_text(json.dumps(vocab))
    (dirpath / "merges.txt").write_text("#version: 0.2\n")
    return vocab


@pytest.fixture(scope="module")
def images():
    rng = np.random.default_rng(0)
    return [Image.fromarray(rng.integers(0, 255, (80, 100, 3), dtype=np.uint8)) for _ in range(3)]


@pytest.fixture(scope="module")
def tiny_blip(tmp_path_factory):
    d = tmp_path_factory.mktemp("blip")
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "a", "dog", "on", "grass", "photo", "of"]
    (d / "vocab.txt").write_text("\n".join(words))
    tok = transformers.BertTokenizer(str(d / "vocab.txt"))
    vis = transformers.BlipVisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                                        num_attention_heads=2, image_size=64, patch_size=16, projection_dim=16)
    txt = transformers.BlipTextConfig(vocab_size=len(words), hidden_size=32, encoder_hidden_size=32,
                                      intermediate_size=64, num_hidden_layers=1, num_attention_heads=2,
                                      max_position_embeddings=32, bos_token_id=2, eos_token_id=3,
                                      sep_token_id=3, pad_token_id=0, projection_dim=16)
    cfg = transformers.BlipConfig(text_config=txt.to_dict(), vision_config=vis.to_dict(), projection_dim=16)
    torch.manual_seed(0)
    model = transformers.BlipForConditionalGeneration(cfg)
    proc = transformers.BlipProcessor(
        image_processor=transformers.BlipImageProcessor(size={"height": 64, "width": 64}), tokenizer=tok)
    return model, proc


@pytest.fixture(scope="module")
def tiny_clip(tmp_path_factory):
    d = tmp_path_factory.mktemp("clip")
    vocab = _write_bpe(d, eow=True, specials=["<|startoftext|>", "<|endoftext|>"])
    tok = transformers.CLIPTokenizer(str(d / "vocab.json"), str(d / "merges.txt"))
    txt = transformers.CLIPTextConfig(vocab_size=len(vocab), hidden_size=32, intermediate_size=64,
                                      num_hidden_layers=1, num_attention_heads=2, max_position_embeddings=77,
                                      projection_dim=16, bos_token_id=vocab["<|startoftext|>"],
                                      eos_token_id=vocab["<|endoftext|>"])
    vis = transformers.CLIPVisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                                        num_attention_heads=2, image_size=64, patch_size=16, projection_dim=16)
    cfg = transformers.CLIPConfig(text_config=txt.to_dict(), vision_config=vis.to_dict(), projection_dim=16)
    torch.manual_seed(0)
    model = transformers.CLIPModel(cfg)
    proc = transformers.CLIPProcessor(
        image_processor=transformers.CLIPImageProcessor(size={"shortest_edge": 64},
                                                        crop_size={"height": 64, "width": 64}), tokenizer=tok)
    return model, proc


@pytest.fixture(scope="module")
def tiny_vitgpt2(tmp_path_factory):
    d = tmp_path_factory.mktemp("vitgpt2")
    vocab = _write_bpe(d, eow=False, specials=["<|endoftext|>"])
    eos = vocab["<|endoftext|>"]
    tok = transformers.GPT2Tokenizer(str(d / "vocab.json"), str(d / "merges.txt"))
    enc = transformers.ViTConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                                 num_attention_heads=2, image_size=64, patch_size=16)
    dec = transformers.GPT2Config(vocab_size=len(vocab), n_embd=32, n_layer=1, n_head=2, n_positions=32,
                                  bos_token_id=eos, eos_token_id=eos)
    cfg = transformers.VisionEncoderDecoderConfig.from_encoder_decoder_configs(enc, dec)
    cfg.decoder_start_token_id = eos
    cfg.pad_token_id = eos
    cfg.eos_token_id = eos
    torch.manual_seed(0)
    model = transformers.VisionEncoderDecoderModel(cfg)
    model.generation_config.decoder_start_token_id = eos
    model.generation_config.pad_token_id = eos
    model.generation_config.eos_token_id = eos
    ip = transformers.ViTImageProcessor(size={"height": 64, "width": 64})
    return model, ip, tok


def test_blip_captioner_batch_inference(tiny_blip, images):
    model, proc = tiny_blip
    cap = BlipCaptioner(model=model, processor=proc, device="cpu", config=FAST)
    out = cap.caption_batch(images)
    assert len(out) == len(images)
    assert all(isinstance(r.text, str) and r.time_ms > 0 for r in out)
    assert cap.caption(images[0]).text == out[0].text  # deterministic beam search


def test_vitgpt2_captioner_batch_inference(tiny_vitgpt2, images):
    model, ip, tok = tiny_vitgpt2
    cap = VitGpt2Captioner(model=model, image_processor=ip, tokenizer=tok, device="cpu", config=FAST)
    out = cap.caption_batch(images[:2])
    assert len(out) == 2 and all(isinstance(r.text, str) for r in out)


def test_clip_scorer_returns_unit_embeddings_and_cosines(tiny_clip, images):
    model, proc = tiny_clip
    clip = ClipScorer(model=model, processor=proc, device="cpu")
    e = clip.embed_image(images[0])
    assert e.shape == (16,) and abs(float(np.linalg.norm(e)) - 1.0) < 1e-5
    cos = clip.text_cosines(e, ["a dog on grass", "a photo of a dog"])
    assert cos.shape == (2,) and np.all(np.abs(cos) <= 1.0 + 1e-6)
    assert clip.text_cosines(e, []).shape == (0,)
    t = ClipTextEmbedder(clip).embed(["a dog", "a cat", "a dog"])
    assert t.shape == (3, 16) and np.allclose(t[0], t[2], atol=1e-6)


def test_full_pipeline_with_real_model_classes(tiny_blip, tiny_clip, tiny_vitgpt2, images):
    """Whole pipeline (enhance -> BLIP -> CLIP -> select) using the real wrappers on tiny networks."""
    blip = BlipCaptioner(model=tiny_blip[0], processor=tiny_blip[1], device="cpu", config=FAST)
    clip = ClipScorer(model=tiny_clip[0], processor=tiny_clip[1], device="cpu")
    sec = VitGpt2Captioner(model=tiny_vitgpt2[0], image_processor=tiny_vitgpt2[1],
                           tokenizer=tiny_vitgpt2[2], device="cpu", config=FAST)
    cfg = AppConfig()
    cfg.selector.use_secondary_on_uncertain = True
    pipe = CaptioningPipeline(blip, clip, ClipTextEmbedder(clip), sec, cfg)
    res = pipe.run(images[0])
    assert set(res.candidates.captions) == {"original", "denoised", "sharpened", "brightness_contrast", "gamma"}
    assert all(s.clip_cosine is not None for s in res.signals.values())
    assert res.selection.selected_caption is not None
    json.dumps(res.to_dict(), default=str)  # exportable


def test_missing_weights_raise_model_load_error(tmp_path):
    cap = BlipCaptioner(model_name=str(tmp_path / "does-not-exist"), device="cpu", cache_dir=str(tmp_path))
    with pytest.raises(ModelLoadError):
        cap.load()
    with pytest.raises(ModelLoadError):
        ClipScorer(model_name=str(tmp_path / "nope"), device="cpu", cache_dir=str(tmp_path)).load()
