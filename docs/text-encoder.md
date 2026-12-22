# Kimodo's text encoder

`motion.elf` turns a prompt into the 4096 floats Kimodo reads with Qwen3-Embedding-0.6B, a LoRA and a projector ([ubaada/kimodo-qwen3-0.6b-adapter](https://huggingface.co/ubaada/kimodo-qwen3-0.6b-adapter), [code](https://github.com/ubaada/kimodo-qwen-adapter)). It replaces the LLM2Vec Llama-3-8B encoder, a 15 GB bundle that ran on the host.

- `guest/motion/qwen_tokenizer.cpp` and `text_encoder.cpp` run in the guest on ggml-rd and in `tools/motion_native` on the CPU.
- The first Kimodo job loads the weights: 951 MB on the device. The token embedding stays in the file, and a prompt reads its own rows.
- A prompt is encoded once. `motion_prompt_embedding` still accepts a host's own embedding, which is then used instead.
- A prompt that NFC could change, such as one with combining accents, is an error. Pass composed text.

## Checks

```sh
elixir tools/check_text_encoder.exs --native=<motion_native> --model=models/Kimodo-Qwen3-0.6B-gguf/kimodo-qwen3-0.6b.gguf
```

Clips from prompts on a GPU, with the engine and add-on that `check_bintr.exs` fetches:

```sh
echo 'wave=A person waves hello.' > prompts.txt
build/bintr/cache/godot.linuxbsd.editor.double.x86_64 --path tests/bintr --rendering-driver vulkan --script run_clip.gd -- \
  --elf=$PWD/build/rv64/motion.elf --models=$PWD/models --prompts=$PWD/prompts.txt --out=$PWD/clips
```

## Measured, 2026-12-21

Relative error against the adapter's PyTorch code in F32: 8e-7 on the CPU (64 prompts), 2e-6 in the guest on an RTX 4090 (24 prompts).

Motion quality, by the adapter's own benchmark (TMR-SOMA-RP-v1, 120 frames, 50 steps, one seed) in PyTorch on 256 prompts of ours. The guest runs v1.1; the adapter was trained for v1.2.

| Motion model | Encoder | R@1 | R@5 | R@10 | Similarity |
| --- | --- | --- | --- | --- | --- |
| v1.1 | Llama-3-8B | 35.2% | 66.0% | 77.0% | 0.774 |
| v1.1 | Llama-3-8B, another seed | 33.2% | 64.1% | 75.8% | 0.764 |
| v1.1 | Qwen3-0.6B | 24.2% | 58.2% | 69.5% | 0.729 |
| v1.1 | Llama-3-8B, wrong prompt | 1.2% | 1.6% | 2.7% | 0.520 |
| v1.2 | Llama-3-8B | 28.1% | 65.6% | 77.3% | 0.764 |
| v1.2 | Qwen3-0.6B | 28.9% | 57.8% | 68.0% | 0.734 |

The R@1 difference between the encoders is -10.9 points on v1.1 (95% interval -17.2 to -5.1) and +0.8 on v1.2 (-5.9 to +7.0).
