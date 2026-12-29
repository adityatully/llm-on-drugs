import pytest, torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from drugs.calibrate import calibrate

torch.set_num_threads(2)
N = 14  # prompt length


def tiny(dtype=torch.float32):
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=120, hidden_size=48, intermediate_size=96, num_hidden_layers=6,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=12, max_position_embeddings=256,
                      tie_word_embeddings=False, bos_token_id=None, eos_token_id=None, pad_token_id=None)
    cfg._attn_implementation = "eager"
    m = Qwen3ForCausalLM(cfg).eval()
    with torch.no_grad():  # bigger weights: random models are otherwise almost uniform
        for p in m.parameters():
            if p.dim() == 2: p.mul_(4)
    return m.to(dtype)


@pytest.fixture(scope="session")
def model(): return tiny()


@pytest.fixture(scope="session")
def prompt():
    g = torch.Generator().manual_seed(1)
    ids = torch.randint(0, 120, (N,), generator=g)
    kinds = torch.tensor([0, 1, 1] + [2] * 8 + [1] * 3)
    return ids, kinds


@pytest.fixture(scope="session")
def cal(model):
    g = torch.Generator().manual_seed(2)
    seq = lambda: torch.randint(0, 120, (12,), generator=g)
    return calibrate(model, [(seq(), 3) for _ in range(4)],
                     {m: [(seq(), 1) for _ in range(4)] for m in ("positive", "negative", "neutral")})
