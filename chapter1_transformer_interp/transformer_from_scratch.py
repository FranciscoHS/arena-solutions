import math
import os
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import datasets
import einops
import numpy as np
import torch as t
import torch.nn as nn
import wandb
from jaxtyping import Float, Int
from rich import print as rprint
from rich.table import Table
from torch import Tensor
from torch.utils.data import DataLoader
from tqdm.notebook import tqdm
from transformer_lens import HookedTransformer
from transformer_lens.utils import gelu_new, tokenize_and_concatenate
from transformers.models.gpt2.tokenization_gpt2_fast import GPT2TokenizerFast

# Set device
device = t.device("cuda" if t.cuda.is_available() else "cpu")

# Point to ARENA repo for utilities
arena_root = Path.home() / "ARENA_3.0"
chapter = "chapter1_transformer_interp"
section = "part1_transformer_from_scratch"
exercises_dir = arena_root / chapter / "exercises"
sys.path.append(str(exercises_dir))

# Import ARENA utilities
import part1_transformer_from_scratch.solutions as solutions
import part1_transformer_from_scratch.tests as tests
from plotly_utils import imshow

MAIN = __name__ == "__main__"

# loads up the GPT-2 small model
# 117 million parameters, 12 layers, dating back to 2019

reference_gpt2 = HookedTransformer.from_pretrained(
    "gpt2-small",
    fold_ln=False,
    center_unembed=False,
    center_writing_weights=False,  # you'll learn about these arguments later!
)

# check out some of the model's tokenizer's vocabulary
# obtained by Byte-Pair encoding, progressively merging most common pairs starting with the 256 ASCII characters

sorted_vocab = sorted(list(reference_gpt2.tokenizer.vocab.items()), key=lambda n: n[1])

print(sorted_vocab[:20])
print()
print(sorted_vocab[250:270])
print()
print(sorted_vocab[990:1010])
print()
print(sorted_vocab[-20:])

