from minicons import scorer
import torch
import numpy as np

from transformers import AutoModelForCausalLM, AutoTokenizer

geppetto = AutoModelForCausalLM.from_pretrained(
    "LorenzoDeMattei/GePpeTto", return_dict=True
)
geppetto_tokenizer = AutoTokenizer.from_pretrained(
    "LorenzoDeMattei/GePpeTto", use_fast=True
)
model = scorer.IncrementalLMScorer(geppetto, tokenizer=geppetto_tokenizer, device="cpu")

logprobs = model.token_score(
    "Gianni vide il figlio dei medici che correva la maratona",
    surprisal=True,
    base_two=True,
)

print(logprobs)

logprobs = model.token_score(
    "Gianni vide il figlio dei medici che correvano la maratona",
    surprisal=True,
    base_two=True,
)

print(logprobs)

logprobs = model.token_score(
    "Gianni viveva con il figlio dei medici che correva la maratona",
    surprisal=True,
    base_two=True,
)

print(logprobs)

logprobs = model.token_score(
    "Gianni viveva con il figlio dei medici che correvano la maratona",
    surprisal=True,
    base_two=True,
)

print(logprobs)
