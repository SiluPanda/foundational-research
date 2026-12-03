# Foundational Research

Independent open-source experiments, fine-tuning pipelines, notebooks, and evaluation suites for specialized small language and vision-language models.

> **Disclaimer:** This repository is an independent personal research project maintained in a personal capacity and does not represent any employer.

## Projects

| Project | Base Model | Weights (Hugging Face) | Highlights |
| :--- | :--- | :--- | :--- |
| **[`text-json-light/`](./text-json-light/)** | Gemma 4 E4B (`unsloth/gemma-4-E4B-it`) | [`silupanda/foundational-research-text-json-light`](https://huggingface.co/silupanda/foundational-research-text-json-light) | **v3 Maximum-Accuracy** printed, handwritten, smartphone-photo, fax, stamped, fine-print, rotated & table Document-to-JSON specialist (Full BF16 `r=64` rsLoRA, `1,120` Gemma 4 vision tokens, 13 datasets + Stage-2 Hard-Mined 6-Reward Vision GRPO; **100% strict JSON with 0/65 fallbacks**, **95.39% 13-source Soft F1**, **93.50% 45-doc Soft F1**, **92.32% 25-doc core Soft F1**, **98.56% handwritten**, **98.80% printed**, **71.48% FUNSD**) |

## License

Apache 2.0 — see [LICENSE](./LICENSE).
