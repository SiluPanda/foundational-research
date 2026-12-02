# Foundational Research

Independent open-source experiments, fine-tuning pipelines, notebooks, and evaluation suites for specialized small language and vision-language models.

> **Disclaimer:** This repository is an independent personal research project maintained in a personal capacity and does not represent any employer.

## Projects

| Project | Base Model | Weights (Hugging Face) | Highlights |
| :--- | :--- | :--- | :--- |
| **[`text-json-light/`](./text-json-light/)** | Gemma 4 E4B (`unsloth/gemma-4-E4B-it`) | [`silupanda/foundational-research-text-json-light`](https://huggingface.co/silupanda/foundational-research-text-json-light) | Printed + handwritten + smartphone-photo + fax + table Document-to-JSON specialist (`r=32` rsLoRA + Diff-LR + Stage-2 Verifiable-Reward Vision GRPO + Fast-Path XGrammar JSON decoding; **100% strict JSON**, **97.5% handwritten F1**, **96.0% printed F1**, **88.9% overall core Soft F1**) |

## License

Apache 2.0 — see [LICENSE](./LICENSE).
