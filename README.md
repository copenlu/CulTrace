# CulTrace

Codebase for the paper *"Entangled in Representations: Mechanistic
Investigation of Cultural Biases in Large Language Models"*.

CulTrace traces cultural knowledge through the layers of an LLM: it runs a
target model on a culturally-grounded question, caches the hidden states at
every layer, and asks a trained decoder to describe those activations in
natural language.

> **Status:** code release in progress. The decoder backbone (`lit/`) is
> here; the CulTrace pipeline, analysis code, and data are being cleaned up
> and will land shortly.

## What's here

| Path | |
|---|---|
| `lit/` | [LatentQA](https://github.com/aypan17/latentqa) — the decoder training and activation-reading code CulTrace builds on |
| `data/train/`, `data/eval/` | LatentQA decoder training data |
| `controls/`, `prompts/` | LatentQA control and prompt definitions |
| `docs/README.latentqa.md` | LatentQA's original README |

## Licensing

This repository carries two licenses. See `NOTICE` for the file-by-file
mapping.

- `lit/` and the other files inherited from LatentQA: **Apache-2.0**
  (`LICENSE.Apache-2.0`)
- CulTrace's own code: **MIT** (`LICENSE`)

## Citation

CulTrace builds on LatentQA; if you use the decoder machinery in `lit/`,
please cite:

```bibtex
@article{pan2024latentqa,
  title   = {LatentQA: Teaching LLMs to Decode Activations Into Natural Language},
  author  = {Pan, Alexander and Chen, Lijie and Steinhardt, Jacob},
  journal = {arXiv preprint arXiv:2412.08686},
  year    = {2024}
}
```
