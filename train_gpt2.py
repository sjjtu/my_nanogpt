from dataclasses import dataclass
import torch.nn as nn

class CausalSelfAttention(nn.Module):
    def __init__(self, config, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert config.n_embd % config.n_head == 0
        # key, query, value proj for all heads - in batch
        self.c_attn = nn.Linear(config.n_embd, 3*config.n_embd)
        # output proj
        self.c_proj = nn.Linear(config.n_embd, 3 * config.n_embd)
        #regularization
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        


class MLP(nn.Module):
    def __init__(self, config, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.c_fc = nn.Linear(config.n_embd, 4* config.n_embd)
        self.gelu = nn.Linear(approximate='tanh')
        self.c_proj = nn.Linear(4* config.n_embd, config.n_embd)

class Block(nn.Module):
    def __init__(self, config, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


@dataclass
def ChatGPTConfig():
    block_size: int = 123
    vocab_size: int = 123
    n_layer: int = 6
    n_head: int = 1
    n_embd: int = 1


class GPT(nn.Module):

    def __init__(self, config):
        super.__init__()
        self.config = config

        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd),
            wpe = nn.Embedding(config.block_size, config.n_embd),
            h = nn.ModuleList([Block(config)for _ in range(config.n_layer)]),
            ln_f = nn.LayerNorm(config.n_embd)
        ))

        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
