"""CPU-only page fixture. Keep the page's layer and head indices, with narrow vectors."""
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from .calibrate import calibrate

START, END = 256, 257


class Bytes:
    def __len__(self):
        return 258

    def get_added_vocab(self):
        return {"<|im_start|>": START, "<|im_end|>": END}

    def apply_chat_template(self, msgs, **kw):
        return f"<|im_start|>user\n{msgs[0]['content']}<|im_end|>\n<|im_start|>assistant\n"

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        ids, spans, i = [], [], 0
        while i < len(text):
            special = next(((t, n) for t, n in self.get_added_vocab().items() if text.startswith(t, i)), None)
            new, size = ([special[1]], len(special[0])) if special else (list(text[i].encode()), 1)
            ids.extend(new)
            spans.extend([(i, i + size)] * len(new))
            i += size
        return {"input_ids": ids, "offset_mapping": spans}

    def decode(self, ids, **kw):
        return bytes(i for i in ids if i < 256).decode("utf-8", "replace")


def load_tiny():
    torch.set_num_threads(2)
    torch.random.default_generator.manual_seed(0)
    cfg = Qwen3Config(vocab_size=258, hidden_size=32, intermediate_size=512, num_hidden_layers=36,
                      num_attention_heads=32, num_key_value_heads=2, head_dim=2, tie_word_embeddings=False,
                      bos_token_id=None, eos_token_id=END, pad_token_id=None)
    cfg._attn_implementation = "eager"
    with torch.device("cpu"):
        model = Qwen3ForCausalLM(cfg).eval()
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() == 2:
                p.mul_(4)
    g = torch.Generator().manual_seed(2)

    def examples(start):
        return [(torch.randint(0, 250, (12,), generator=g), start) for _ in range(4)]

    cal = calibrate(model, examples(3), {k: examples(1) for k in ("positive", "negative", "neutral")})
    return Bytes(), model, cal
