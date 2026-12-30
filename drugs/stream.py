"""One live run for the page, word piece by word piece, in the events of docs/run_format.md.

Always the same three rows: 0 normal, 1 drugged, 2 shadow (normal model, drugged words). A run without a drug uses
the same shape, so that bf16 rounding cannot change a word of the normal answer between the two runs.
"""
import base64
import time

import torch

from .engine import Row, paint_to_dose, token_kinds

PAGE_DRUGS = ("stimulant", "hallucinogen", "deliriant", "euphoric", "placebo")
MAX_PROMPT, MAX_NEW = 200, 100
CHANGE_MAX = 8.0  # measured 2026-12-31: about the 99th percentile at 80% dose (7.4 to 8.6, but 0.9 for the hallucinogen)


class Refused(ValueError):
    """The request is not valid. The message is safe to show to a visitor."""


class Pieces:
    """Token ids -> text pieces. Joined, they are the exact answer. A character split over tokens comes with its last one.
    Half a character at the very end of an answer (cut by the token limit) is left out."""
    def __init__(self, tok):
        self.tok, self.ids, self.sent = tok, [], ""

    def add(self, token):
        self.ids.append(token)
        text = self.tok.decode(self.ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        text = text.rstrip("\ufffd")  # half a character at the end: wait for the rest
        if not text.startswith(self.sent): return ""
        piece, self.sent = text[len(self.sent):], text
        return piece


def check_request(tok, body):
    """Returns (prompt, drug, paint) or raises Refused. drug and paint are None for the normal answer alone."""
    if not isinstance(body, dict) or not set(body) <= {"prompt", "drug", "paint"}:
        raise Refused("This request is not valid.")
    prompt, drug, paint = body.get("prompt"), body.get("drug"), body.get("paint")
    if not isinstance(prompt, str) or not prompt.strip():
        raise Refused("Please write a prompt first.")
    if len(prompt) > 20 * MAX_PROMPT:  # before the tokenizer sees it
        raise Refused(f"This prompt is too long. The limit is {MAX_PROMPT} tokens, about 150 words.")
    try:
        prompt.encode()
    except UnicodeEncodeError:
        raise Refused("This prompt has a broken character.") from None
    if any(t in prompt for t in tok.get_added_vocab()):  # <|im_start|> and friends would change the chat format
        raise Refused("This prompt has a control code of the model. Please remove it.")
    if len(tok(prompt, add_special_tokens=False)["input_ids"]) > MAX_PROMPT:
        raise Refused(f"This prompt is too long. The limit is {MAX_PROMPT} tokens, about 150 words.")
    if drug is None:
        if paint is not None: raise Refused("Paint needs a drug.")
        return prompt, None, None
    if drug not in PAGE_DRUGS:
        raise Refused("This drug does not exist.")
    if not isinstance(paint, list) or not 0 < len(paint) <= MAX_NEW or not all(
            type(a) in (int, float) and 0 <= a <= 1 for a in paint):  # NaN fails both comparisons
        raise Refused("This paint is not valid.")
    if paint[0] != 0:
        raise Refused("The first word always stays sober.")
    return prompt, drug, [float(a) for a in paint]


@torch.inference_mode()
def to_bytes(change, top=CHANGE_MAX):
    """change [36, 33] -> base64 of 1,188 bytes, C order. byte = round(255 * min(value, max) / max)"""
    b = (change.clamp(0, top) * (255 / top)).round().to(torch.uint8)
    return base64.b64encode(b.cpu().numpy().tobytes()).decode()


def stream(engine, tok, eos, prompt, drug=None, paint=None, name=None, seed=0, max_new=MAX_NEW):
    """Yields (event, body). drug: a Drug object, name: its name on the page. The caller checks the request first."""
    t0 = time.time()
    yield "start", {"format": 1, "prompt": prompt, "drug": name, "seed": seed, "paint": paint, "repairs": [], "change_max": CHANGE_MAX}
    dev = engine.m.device
    ids, kinds = (x.to(dev) for x in token_kinds(tok, prompt))
    dose = paint_to_dose(paint, max_new) if drug is not None else [0.0] * max_new
    rows = [Row(), Row(drug=drug, shadow=2), Row(reads=1)]
    tokens = engine.start(ids, kinds, rows, max_new).argmax().repeat(3)
    writers = {0: "normal", 1: "drugged"} if drug is not None else {0: "normal"}
    pieces, done = {r: Pieces(tok) for r in writers}, set()
    came, data = 0.0, to_bytes(torch.zeros(engine.L, engine.H + 1))  # the first token is chosen by the sober prompt
    for i in range(max_new):
        now = tokens.tolist()
        if drug is not None and 0 not in done and (now[0] in eos) != (i >= len(paint)):
            raise Refused("The paint does not fit the normal answer. Please get the answer again.")
        for r, row in writers.items():
            if r in done: continue
            if now[r] in eos:
                done.add(r); continue
            body = {"row": row, "i": i, "text": pieces[r].add(now[r])}
            yield "token", {**body, "dose": came, "change": data} if r == 1 else body
        if len(done) == len(writers) or i == max_new - 1:
            break
        scores, info = engine.step(tokens, dose[i])
        tokens = scores.argmax(-1)
        tokens[2] = tokens[1]
        if drug is not None and 1 not in done:
            change = info["change"][1]
            if not (torch.isfinite(change).all() and torch.isfinite(scores[1]).all()):
                raise FloatingPointError("the drugged row produced NaN or infinity")
            came, data = dose[i], to_bytes(change)
    yield "done", {"seconds": round(time.time() - t0, 2)}
