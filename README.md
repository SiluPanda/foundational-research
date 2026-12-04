# Foundational Research

Independent open-source experiments, fine-tuning pipelines, notebooks, and evaluation suites for specialized small language and vision-language models.

> **Disclaimer:** This repository is an independent personal research project maintained in a personal capacity and does not represent any employer.

## Projects

| Project | Base Model | Weights (Hugging Face) | Highlights |
| :--- | :--- | :--- | :--- |
| **[`text-json-light/`](./text-json-light/)** | Gemma 4 E4B (`unsloth/gemma-4-E4B-it`) | [`silupanda/foundational-research-text-json-light`](https://huggingface.co/silupanda/foundational-research-text-json-light) | **v4 Ultimate** real-world Document-to-JSON specialist trained on **NVIDIA A100-SXM4-80GB** in Full BF16 (`r=64` rsLoRA, `1,120` Gemma 4 vision tokens at `1408px`, 16 uncapped sources / `4,892` views — `81.5%` real-world). Benchmarked head-to-head across **473 full official public test documents**: **87.53% weighted Soft F1** (+23.21 pp vs v3), **96.05%** full CORD-100, **98.44%** full Invoices-26, **93.03%** FinTabNet SEC 10-K tables (+90.96 pp vs v3), **85.66%** WildReceipt (+33.69 pp), **75.84%** PubTabNet (+71.07 pp), **71.05%** full FUNSD-47 (`100%` strict JSON, +4.20 pp), and **86.11% Zero-Shot SROIE** (+32.12 pp on unseen retail receipts). |

## License

Apache 2.0 — see [LICENSE](./LICENSE).
