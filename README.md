# Rowhide

Rowhide runs large language models on a MacBook with only a part of the model in memory. The rest stays on the SSD until it's needed.

This works for mixture-of-experts models. Such a model is mostly made of *experts*, small networks of which each token uses only a few. In MiniCPM5 it's 16 of the 160 in each layer, so the others can wait on the SSD.

On my M2 Pro, Rowhide writes answers 1.4 to 2 times as fast as llama.cpp:

<p>
  <picture>
    <source media="(prefers-color-scheme: dark) and (min-width: 1160px)" srcset="docs/speed-dark.svg">
    <source media="(prefers-color-scheme: dark)" srcset="docs/speed-dark-narrow.svg">
    <source media="(max-width: 1159px)" srcset="docs/speed-light-narrow.svg">
    <img src="docs/speed-light.svg" alt="Tokens per second while MiniCPM5-15B-A2.5B, a 9.1 GB file, writes an answer on a MacBook Pro with M2 Pro. With all experts in memory, Rowhide uses 9.2 GB: llama.cpp 67.8, Rowhide 105.1, 1.6 times as fast. With half of them in memory, 5.1 GB: 11.2 and 22.5, 2.0 times. With a quarter, 3.0 GB: 7.5 and 10.7, 1.4 times.">
  </picture>
</p>

llama.cpp had the same space for experts, and it also read the others from the SSD.

This model would fit into my 16 GB. I limited the memory on purpose, to see what happens when a model doesn't fit. I haven't run a larger one yet.

## Why it's faster

The SSD of this MacBook reads about 3.3 GB per second, its memory 193. As soon as some experts are on the SSD, most of the time goes into waiting for them.

- **Several reads at once.** Rowhide asks the SSD for several missing experts together, not for one after the other.
- **The right experts stay.** It keeps those in memory that the recent text used most.
- **The GPU stays awake.** When the GPU has to wait for the SSD, it slows down, and in my trials the next layer then took about twice as long. So Rowhide gives it some useless work in the meantime. [MiniMesh](https://arxiv.org/abs/2612.03838) had reported something similar on an M4.
- **Fewer small steps.** This one helps when everything is in memory. The GPU loses time between steps, so small ones are merged into large ones. I worked that out in [dram-per-token](https://github.com/koshibatRL/dram-per-token).

## Try it

You need an Apple silicon Mac and the Xcode command line tools. The model is a 5.2 GB download with a license of its own.

```bash
git clone https://github.com/koshibatRL/rowhide
cd rowhide
make
curl -L -O https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF/resolve/main/LFM2.5-8B-A1B-Q4_K_M.gguf
build/rowhide ask LFM2.5-8B-A1B-Q4_K_M.gguf "Why is the sky blue?"
```

All experts stay in memory unless you say otherwise. This keeps half of them there:

```bash
build/rowhide --share 0.5 ask LFM2.5-8B-A1B-Q4_K_M.gguf "Why is the sky blue?"
```

## What it can't do yet

Rowhide is young, and so far more of an engine than a tool for every day.

- **Two models only:** LFM2.5-8B-A1B and [MiniCPM5-15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF), both as Q4_K_M. It refuses any other.
- **Long questions take minutes.** The answer comes fast, but the question goes in one token at a time.
- **One question, one answer.** There are no conversations, no temperature, and no server for other programs.
- **One Mac tested,** an M2 Pro with 16 GB and macOS 27.

I'm working on the middle two right now.

## How I measured

Both programs answered 12 questions with 128 tokens each. They took turns, and everything ran twice. llama.cpp is b13728 from December 27, 2026. Its cache for experts had the same size as Rowhide's, but I didn't measure how much memory it used in all. Both always took the most likely token, without speculative decoding. macOS likes to keep a copy of files in spare memory. When experts were on the SSD, neither program could use that copy.

`bench/speed.py` repeats the measurement. The times of all answers are [next to it](bench/MiniCPM5-15B-A2.5B-Q4_K_M.json).

## Are the answers right?

A slow second program calculates the same model in double precision, and the tests compare the two. With experts on the SSD, the results have to be the same as without, down to the last bit. I also put 40 mistakes into the engine on purpose, one at a time, to see if the tests notice. They found all 40.

`make check` runs the tests in about a minute, with tiny models that it makes itself. `python3 tests/gate.py MODEL.gguf` compares a real model, which takes a few minutes.

## More

- [Design notes](docs/design.md) and a [log](docs/log.md) of what I calculated, tried and measured, both in Japanese
- The name comes from the *rows* of DRAM, and from an idea that isn't built yet: guess early which experts come next, and *hide* the reads behind the calculation. [SP-MoE](https://arxiv.org/abs/2510.10302) and others do this between a GPU and its host memory.

I wrote Rowhide with Claude, from scratch in C++ and Metal, without MLX or ggml. MIT license. The tokenizer and the block formats of the weights follow llama.cpp, which has the same license (Copyright 2023-2026 The ggml authors).
