# Simple LLM Quantizations

For CSEN 338 final project.

In this repo, we create a simple symmetric quantizer and an asymmetric group-wise quantizer.

Here are some of our metrics:

| LLM | VRAM Usage | Perplexity | Δ Perplexity | Tokens/second |
| :--- | :--- | :--- | :--- | :--- |
| Original Llama3 | 14.96GB | 26.1888 | 0 | 41.18 |
| Symmetric Linear Quantizer | 7.98GB | 26.6036 | 0.4148 | 13.60 |
| Asymmetric Linear Quantizer | 8.19GB | 26.1584 | -0.0304 | 9.36 |


