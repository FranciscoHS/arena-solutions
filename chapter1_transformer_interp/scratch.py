# %%
%load_ext autoreload
%autoreload 2

# %%
import os
import sys

# Set working directory for ARENA's solutions.py to find its chapter
os.chdir(os.path.expanduser("~/ARENA_3.0/chapter1_transformer_interp/exercises"))

# Add my code to the path
sys.path.insert(0, os.path.expanduser("~/arena-solutions"))

# Add ARENA exercises to the path
sys.path.append(os.path.expanduser("~/ARENA_3.0/chapter1_transformer_interp/exercises"))

import math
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

# Import ARENA utilities
import part1_transformer_from_scratch.solutions as solutions
import part1_transformer_from_scratch.tests as tests
from plotly_utils import imshow

# Import my code
from chapter1_transformer_interp.my_transformer import LayerNorm, Config, Embed, PosEmbed, Attention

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

reference_text = "This is terribly confusing"
tokens = reference_gpt2.to_tokens(reference_text).to(device)
print(tokens)
print(tokens.shape)
print(reference_gpt2.to_str_tokens(tokens))

# this runs the model on the (tokenized) input sequence
logits, cache = reference_gpt2.run_with_cache(tokens)
# From our input of shape [batch, seq_len], we get output of shape [batch, seq_len, vocab_size]. 
# The [i, j, :]-th element of our output is a vector of logits representing our prediction for the j+1-th token in the i-th sequence.
print(logits.shape)

# now we go from logits to probabilities using softmax
# naturally this does not change the shape, just normalizes the values along the last dimension
probs = logits.softmax(dim=-1)
print(probs.shape)

# this gets the most likely next token (the one with highest probability) for the last position in the sequence
next_token = logits[0, -1].argmax(dim=-1)
# and this converts it to a string
next_char = reference_gpt2.to_string(next_token)
print(repr(next_char))

# we can now feed this back into the model to get the token after that, and loop that process

print(f"Sequence so far: {reference_gpt2.to_string(tokens)[0]!r}")

for i in range(10):
    print(f"{tokens.shape[-1] + 1}th char = {next_char!r}")
    # Define new input sequence, by appending the previously generated token
    tokens = t.cat([tokens, next_token[None, None]], dim=-1)
    # Pass our new sequence through the model, to get new output
    logits = reference_gpt2(tokens)
    # Get the predicted token at the end of our sequence
    next_token = logits[0, -1].argmax(dim=-1)
    # Decode and print the result
    next_char = reference_gpt2.to_string(next_token)

# shapes of activations of our model
for activation_name, activation in cache.items():
    # Only print for first layer
    if ".0." in activation_name or "blocks" not in activation_name:
        print(f"{activation_name:30} {tuple(activation.shape)}")

# As a reference - note there's a lot of stuff we don't care about in here, to do with library internals or other architectures
print(reference_gpt2.cfg)
# This indeed a lot of stuff!

def rand_float_test(cls, shape):
    cfg = Config(debug=True)
    layer = cls(cfg).to(device)
    random_input = t.randn(shape).to(device)
    print("Input shape:", random_input.shape)
    output = layer(random_input)
    if isinstance(output, tuple):
        output = output[0]
    print("Output shape:", output.shape, "\n")


def rand_int_test(cls, shape):
    cfg = Config(debug=True)
    layer = cls(cfg).to(device)
    random_input = t.randint(100, 1000, shape).to(device)
    print("Input shape:", random_input.shape)
    output = layer(random_input)
    if isinstance(output, tuple):
        output = output[0]
    print("Output shape:", output.shape, "\n")


def load_gpt2_test(cls, gpt2_layer, input):
    cfg = Config(debug=True)
    layer = cls(cfg).to(device)
    layer.load_state_dict(gpt2_layer.state_dict(), strict=False)
    print("Input shape:", input.shape)
    orig_input = input.clone()
    output = layer(orig_input)
    assert t.allclose(input, orig_input), "Input has been modified, make sure operations are not done in place"
    if isinstance(output, tuple):
        output = output[0]
    print("Output shape:", output.shape)
    try:
        reference_output = gpt2_layer(input)
    except:
        reference_output = gpt2_layer(input, input, input)
    print("Reference output shape:", reference_output.shape, "\n")
    comparison = t.isclose(output, reference_output, atol=1e-4, rtol=1e-3)
    print(f"{comparison.sum() / comparison.numel():.2%} of the values are correct\n")
    assert 1 - (comparison.sum() / comparison.numel()) < 1e-5, (
        "More than 0.01% of the values are incorrect"
    )

# first entry is batch size, second sequence length, then d_model
test_params_rand = [2, 4, 768]

# this just checks we get the right dimensions after LayerNorming
rand_float_test(LayerNorm, test_params_rand)

# same, but when the input is ints rather than floats
rand_int_test(LayerNorm, test_params_rand)

# and now we check whether our implementation matches that of GPT2
test_input = t.randn(1, 10, 768).to(device)

load_gpt2_test(LayerNorm, reference_gpt2.ln_final, test_input)

# similar tests for Embed
rand_int_test(Embed, [2, 4])
load_gpt2_test(Embed, reference_gpt2.embed, tokens)

# and again for PosEmbed
rand_int_test(PosEmbed, [2, 4])
load_gpt2_test(PosEmbed, reference_gpt2.pos_embed, tokens)

# now testing causal mask
tests.test_causal_mask(Attention.apply_causal_mask)