"""DeepSeek-V4.1-Flash-1214 prompt encoding for oMLX's deepseek_v41 processor.

oMLX renders V4.1 chats with a copy of the V4.1 release encoder and then runs
the whole prompt string through the tokenizer, so any text that spells a
control token (``<｜User｜>``, ``</think>``, DSML tags ...) inside user input
or a tool result becomes that control token. The 1214 release ships a newer
encoder (``vendor/deepseek_v41_1214_encoding.py``, authoritative per its model
card) that differs in three ways:

  * template markers keep their token ids, while the same strings in caller
    text are encoded as ordinary text (``tokenize_prompt``);
  * tool results may carry image blocks, which are placed in prompt order;
  * in thinking mode without tool definitions the reasoning of the current
    agent turn is kept across its tool results.

This module swaps ``Processor.apply_chat_template`` for one that renders with
the 1214 encoder and returns oMLX's own ``TokenizedPrompt`` (the str subclass
carrying token ids that ERNIE 5.5 uses), so the engine takes the ids as
rendered. Prompts with images keep the str path (the V4.1 processor expands
image tokens itself); ``Processor.__call__`` then tokenizes the span-carrying
prompt literally as well.

One deliberate deviation from the reference: text that contains the image
placeholder is not rejected but sanitised to ``[image]``, as oMLX does, so a
pasted transcript cannot fail a request.

Independent of steering: a pin mismatch disables only this module.
"""

from __future__ import annotations

import copy
import logging

from .vendor import deepseek_v41_1214_encoding as ref

logger = logging.getLogger("omlx_steer")

MODULE = "omlx.patches.deepseek_v41.processing"
# __init__ binds apply_chat_template onto the tokenizer from the (patched) class.
PINNED = {MODULE: ["Processor.apply_chat_template", "Processor.__call__", "Processor.__init__"]}

IMAGE_SANITIZE_REPLACEMENT = "[image]"
stats = {"tokenized": 0, "fallback": 0, "image_prompts": 0}


def _sanitize_text(value):
    if isinstance(value, str) and ref.IMAGE_PLACEHOLDER in value:
        return value.replace(ref.IMAGE_PLACEHOLDER, IMAGE_SANITIZE_REPLACEMENT)
    return value


def _sanitize_blocks(blocks):
    out = []
    for block in blocks:
        if isinstance(block, dict):
            kind = block.get("type")
            if kind == "text" and isinstance(block.get("text"), str):
                block = {**block, "text": _sanitize_text(block["text"])}
            elif kind == "tool_result" and isinstance(block.get("content"), list):
                block = {**block, "content": _sanitize_blocks(block["content"])}
            elif kind == "tool_result":
                block = {**block, "content": _sanitize_text(block.get("content"))}
        out.append(block)
    return out


def sanitize_messages(messages):
    """oMLX's placeholder policy: literal image placeholders in text become ``[image]``."""
    out = []
    for msg in messages:
        msg = dict(msg)
        for key in ("content", "reasoning_content"):
            if isinstance(msg.get(key), str):
                msg[key] = _sanitize_text(msg[key])
            elif isinstance(msg.get(key), list):
                msg[key] = _sanitize_blocks(msg[key])
        if isinstance(msg.get("content_blocks"), list):
            msg["content_blocks"] = _sanitize_blocks(msg["content_blocks"])
        out.append(msg)
    return out


def _strip_suffix(prompt, suffix):
    """``prompt[:-len(suffix)]`` that keeps the control-token spans."""
    cut = len(prompt) - len(suffix)
    spans = tuple(s for s in getattr(prompt, "special_spans", ()) if s[1] <= cut)
    return ref._Prompt(str(prompt)[:cut], spans)


def _backend(tokenizer):
    """The HF fast tokenizer behind oMLX's wrapper, or None."""
    for obj in (tokenizer, getattr(tokenizer, "_tokenizer", None), getattr(tokenizer, "tokenizer", None)):
        if obj is not None and getattr(obj, "backend_tokenizer", None) is not None:
            return obj
    return None


def _tokenize(prompt, tokenizer):
    """Token ids of a rendered prompt: literal for caller text when spans survived."""
    fast = _backend(tokenizer)
    if isinstance(prompt, ref._Prompt) and fast is not None:
        stats["tokenized"] += 1
        return ref.tokenize_prompt(prompt, fast)
    stats["fallback"] += 1
    return tokenizer.encode(str(prompt), add_special_tokens=False)


def install(module) -> None:
    from omlx.patches.ernie5_5.processing import TokenizedPrompt

    Processor = module.Processor
    orig_call = Processor.__call__

    def apply_chat_template(
        self,
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
        thinking_mode=None,
        reasoning_effort=None,
        tools=None,
        continue_final_message=False,
        **kwargs,
    ):
        # Same argument handling as oMLX's V4.1 processor, then the 1214 encoder.
        messages = sanitize_messages(copy.deepcopy(messages))
        if tools:
            if not messages or messages[0]["role"] != "system":
                messages.insert(0, {"role": "system", "content": ""})
            messages[0]["tools"] = tools
        if continue_final_message and messages and messages[-1]["role"] == "assistant":
            messages[-1]["wo_eos"] = True
        mode = thinking_mode or ("thinking" if enable_thinking else "chat")
        prompt = ref.encode_messages(messages, thinking_mode=mode, reasoning_effort=reasoning_effort)
        header = "<｜Assistant｜>" + ("<think>" if mode == "thinking" else "</think>")
        if not add_generation_prompt and prompt.endswith(header):
            prompt = _strip_suffix(prompt, header)
        ids = _tokenize(prompt, self.tokenizer)
        if tokenize:
            return ids
        if self.config.image_token_id in ids:
            # Image prompts go through Processor.__call__, which expands the
            # image tokens; the span-carrying str is tokenized there.
            stats["image_prompts"] += 1
            return prompt
        return TokenizedPrompt(str(prompt), ids)

    image_patches = module.image_patches
    mx = module.mx

    def call(self, text=None, images=None, audio=None, videos=None, **kwargs):
        texts = [text] if isinstance(text, str) else text
        if not (texts and len(texts) == 1 and isinstance(texts[0], ref._Prompt)):
            return orig_call(self, text=text, images=images, audio=audio, videos=videos, **kwargs)
        # Upstream Processor.__call__ (pinned) with the literal tokenization.
        if audio is not None or videos is not None:
            raise ValueError("DeepSeek V4.1 processor supports text and images")
        ids = _tokenize(texts[0], self.tokenizer)
        images = [] if images is None else images
        if ids.count(self.config.image_token_id) != len(images):
            raise ValueError("Image placeholder count does not match image count")
        expanded, pixels, grids, spans, types = [], [], [], [], []
        image_index = 0
        for token in ids:
            if token != self.config.image_token_id:
                expanded.append(token)
                continue
            patch, h, w, kinds = image_patches(images[image_index], self.config)
            image_index += 1
            spans.append((len(expanded), len(kinds)))
            expanded.extend([token] * len(kinds))
            pixels.append(patch)
            grids.append((h, w))
            types.append(kinds)
        result = {
            "input_ids": mx.array([expanded]),
            "attention_mask": mx.ones((1, len(expanded)), mx.int32),
        }
        if pixels:
            result.update(
                pixel_values=mx.concatenate(pixels),
                image_grids=grids,
                image_spans=spans,
                image_types=types,
            )
        return result

    Processor.apply_chat_template = apply_chat_template
    Processor.__call__ = call

    logger.info("omlx-steer: DeepSeek-V4.1-1214 prompt encoding installed")

