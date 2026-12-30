# Models

Every model comes from its publisher's own repository. Add a row when you add one.

| Model | Used for | Source | Size | Licence |
|-------|----------|--------|-----:|---------|
| `qwen3.5:9b` (Q4_K_M, id `6488c96fa5fa`) | planner and judge VLM | official Ollama library | 6.6 GB | Apache 2.0 |
| `ministral-3:8b` (Q4_K_M, id `1922accd5827`) | independent judge of experiment 3 | official Ollama library, by Mistral AI | 6.0 GB | Apache 2.0 |
| `openai/clip-vit-base-patch32`, image encoder (revision `3d74acf9`) | style profile embedding, CLIP cosine diagnostic | Hugging Face, OpenAI's own repo | 605 MB | MIT (the openai/CLIP repository; the model card names no licence and puts deployed use out of scope) |
| AlexNet, ImageNet weights (`alexnet-owt-7be5be79.pth`) | backbone of the LPIPS metric | download.pytorch.org (torchvision) | 233 MiB | BSD-3 (torchvision); trained on ImageNet, whose terms may apply to the weights |
| LPIPS v0.1 linear layers for AlexNet | LPIPS metric | inside the `lpips` 0.1.4 package (its authors) | 6 KB | BSD |
| `nvidia/segformer-b2-finetuned-ade-512-512` (revision `de01bae2`) | `segment` | Hugging Face, NVIDIA's own repo | 105 MB | NVIDIA Source Code License for SegFormer (model card: "other"); non-commercial research use |
| `CIDAS/clipseg-rd64-refined` (revision `999e0328`) | `ground` | Hugging Face, the authors' repo | 1.2 GB | Apache 2.0 |
| `vinesmsuic/magicbrush-jul7` (revision `d75a9f18`), InstructPix2Pix tuned on MagicBrush, with the pipeline's safety checker | `local_edit` | Hugging Face; a diffusers port of `osunlp/InstructPix2Pix-MagicBrush` by another account, linked from the official MagicBrush README | 5.4 GB | CreativeML OpenRAIL-M |
| `facebook/dino-vits16` (revision `abe3b354`) | DINO similarity of experiment 2 | Hugging Face, Meta's own repo | 87 MB | Apache 2.0 |

The AlexNet weights download on the first use of `eval.metrics.lpips`, into the torch hub cache
(`~/.cache/torch/hub/checkpoints/`). Until then the LPIPS unit test is skipped.

Why `qwen3.5:9b`: [decisions.md](decisions.md).
