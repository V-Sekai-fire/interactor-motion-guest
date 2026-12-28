# interactor-motion-guest

Text-to-motion and style-driven motion models run on the sandbox's ggml runtime as a guest program, for fitting a dress in motion.

## What it is for

The guest generates body motion inside the sandbox from a prompt or a style, so a garment can be checked for clipping while the avatar moves. A Lean route table maps every input of the headset's controller profile to a motion or a named use, and it does not build while any input lacks a route. [RFD66606-2277](https://github.com/V-Sekai-fire/manuals-weftspun/tree/main/rfd/2277-curvenet-cage-refit-and-unified-expressions-in-modular-avatar) owns the in-motion fit.

## Build and run

```sh
tools/build.sh --out build
```

This writes the ELF with a list of the commits it was built against and the licences of what is linked into it. It finds `contract-runtime-guest` and `repository-riscv64-sysroot` through `GUEST_RUNTIME_ROOT` and `RISCV64_SYSROOT`, or under `WEFT_ROOT`, the goal manifest's workspace.

The guest program builds from this checkout, its vendored model ports and the goal manifest's sibling checkouts of `contract-runtime-guest`, `contract-ggml-rd`, `ggml` and `repository-riscv64-sysroot`. It then runs under the sandbox's emulator, natively translated and interpreted, and the two runs must agree:

```sh
elixir tools/build.exs
elixir tools/check_bintr.exs --elf=build/rv64/motion.elf
```

Kimodo reads its prompts through a Qwen3-0.6B text encoder that runs in the guest. Its weights are converted once, from the published base model and adapter:

```sh
hf download Qwen/Qwen3-Embedding-0.6B --local-dir models/qwen
hf download ubaada/kimodo-qwen3-0.6b-adapter --local-dir models/adapter
elixir tools/convert_text_encoder.exs --base=models/qwen --adapter=models/adapter --out=models/Kimodo-Qwen3-0.6B-gguf/kimodo-qwen3-0.6b.gguf
```

[docs/text-encoder.md](docs/text-encoder.md) describes the encoder, its checks and how to generate clips from prompts on a GPU.

The route table builds on its own:

```sh
cd routes
lake build
```

## Status

The `guest` workflow builds `motion.elf` and compares its translated and interpreted runs. The `nix` workflow builds it again with pinned inputs and releases it from `main`.

## Licence

MIT. See [LICENSE](LICENSE). The vendored motion model ports are Apache-2.0.
