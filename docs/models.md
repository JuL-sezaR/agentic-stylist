# Models

Every model comes from its publisher's own repository. Add a row when you add one.

| Model | Used for | Source | Size | Licence |
|-------|----------|--------|-----:|---------|
| `qwen3.5:9b` (Q4_K_M, id `6488c96fa5fa`) | planner and judge VLM | official Ollama library | 6.6 GB | Apache 2.0 |
| `openai/clip-vit-base-patch32`, image encoder (revision `3d74acf9`) | style profile embedding, CLIP cosine diagnostic | Hugging Face, OpenAI's own repo | 605 MB | MIT (the openai/CLIP repository; the model card names no licence and puts deployed use out of scope) |
| AlexNet, ImageNet weights (`alexnet-owt-7be5be79.pth`) | backbone of the LPIPS metric | download.pytorch.org (torchvision) | 233 MiB | BSD-3 (torchvision); trained on ImageNet, whose terms may apply to the weights |
| LPIPS v0.1 linear layers for AlexNet | LPIPS metric | inside the `lpips` 0.1.4 package (its authors) | 6 KB | BSD |

The AlexNet weights download on the first use of `eval.metrics.lpips`, into the torch hub cache
(`~/.cache/torch/hub/checkpoints/`). Until then the LPIPS unit test is skipped.

Why `qwen3.5:9b`: [decisions.md](decisions.md).
