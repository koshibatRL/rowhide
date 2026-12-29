# Rowhide

Rowhide runs large language models on a MacBook with only a part of the model in memory. The rest stays on the SSD until it's needed. With MiniCPM5 on my M2 Pro, it writes answers 1.4 to 2 times as fast as llama.cpp.

It's made for mixture-of-experts models. Such a model consists mostly of *experts*, small networks of which each token uses only a few. In MiniCPM5, it's 16 of the 160 experts in a layer. The others can wait on the SSD.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark) and (min-width: 1160px)" srcset="docs/speed-dark.svg">
    <source media="(prefers-color-scheme: dark)" srcset="docs/speed-dark-narrow.svg">
    <source media="(max-width: 1159px)" srcset="docs/speed-light-narrow.svg">
    <img src="docs/speed-light.svg" alt="Tokens per second while writing an answer with MiniCPM5-15B-A2.5B, a 9.1 GB file, on a MacBook Pro with M2 Pro. With all experts in memory, Rowhide uses 9.2 GB: llama.cpp 67.8, Rowhide 105.1, 1.6 times as fast. With half of them in memory and half on the SSD, 5.1 GB: llama.cpp 11.2, Rowhide 22.5, 2.0 times as fast. With a quarter in memory and the rest on the SSD, 3.0 GB: llama.cpp 7.5, Rowhide 10.7, 1.4 times as fast.">
  </picture>
</p>

llama.cpp had the same space for experts, and it also read the others from the SSD. The model would fit into my 16&nbsp;GB. I limited the memory on purpose, to see what happens when one doesn't fit, and I haven't run a larger one yet.

So far, Rowhide knows only two models, and it's slow at reading long questions. The figure is only about writing the answer.

## Why it's faster

With half of the experts on the SSD, most of the time goes into waiting for it. The SSD reads about 3.3 GB per second, the memory about 193 GB. Both programs ask for several experts at once, and both keep the ones that were used most. These are the differences I know of:

- **The GPU stays awake.** While it waits for the SSD, the GPU has nothing to do, and it slows down. So Rowhide gives it some useless work. In a trial with half of the experts in memory, writing took about 1.4 times as long without this. [MiniMesh](https://arxiv.org/abs/2612.03838) had reported something similar on an M4.
- **Experts go straight to their place.** llama.cpp reads them into a buffer first and copies them from there. I haven't measured what this brings.
- **Fewer steps on the GPU.** The GPU loses time between steps, so Rowhide merges small ones into large ones. This helps most when everything is in memory. The code of the steps is faster, too. I worked out both in [dram-per-token](https://github.com/koshibatRL/dram-per-token), my earlier project.
- **A CPU core stays awake as well,** while it waits for the GPU. In dram-per-token, that made llama.cpp 6% faster and cost about 3 watts.

## Try it

You need an Apple silicon Mac and the Xcode command line tools (`xcode-select --install`). It should work from macOS 15 on, but I've only tested 27.

This downloads [LFM2.5-8B-A1B](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF), the smaller of the two models, not the one in the figure. The file is 5.2&nbsp;GB, and the model has a license of its own. Rowhide gains less with this model: 1.25 to 1.45 times the speed of llama.cpp, measured with a newer version that isn't published yet.

```bash
git clone https://github.com/koshibatRL/rowhide
cd rowhide
make
curl -L -O https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF/resolve/main/LFM2.5-8B-A1B-Q4_K_M.gguf
build/rowhide ask LFM2.5-8B-A1B-Q4_K_M.gguf "Why is the sky blue?"
```

All experts stay in memory unless you say otherwise. With this model, Rowhide then needs 5.2&nbsp;GB. If there isn't enough, it warns you, but macOS may still stop it. So choose a smaller share then. This keeps half of the experts in memory and needs 2.9&nbsp;GB:

```bash
build/rowhide --share 0.5 ask LFM2.5-8B-A1B-Q4_K_M.gguf "Why is the sky blue?"
```

## What it can't do yet

For now, it's an engine and not an everyday tool.

- **Two models only:** LFM2.5-8B-A1B and [MiniCPM5-15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF), both as Q4_K_M files. It refuses other kinds of models.
- **Long questions are slow,** because they go in one token at a time. With MiniCPM5 and all experts in memory, 2,000 tokens take about 20 seconds, where llama.cpp needs 3. With experts on the SSD it's minutes. I'm working on it.
- **One question, one answer.** There are no conversations, no temperature setting, and no server for other programs. I'm testing these, too.
- **One Mac tested,** an M2 Pro with 16 GB.

## How I measured

Both programs answered the same 12 questions, and each answer was 128 tokens long. They took turns, and everything ran twice. llama.cpp is b13728 from December 27, 2026, with `--moe-cache-mib` set to the size of Rowhide's space for experts. I didn't measure how much memory it used in all. Both always took the most likely token, without speculative decoding.

macOS likes to keep a copy of files in spare memory. When experts were on the SSD, neither program could get them from that copy.

`bench/speed.py` repeats the measurement, and here are the [times of all answers](bench/MiniCPM5-15B-A2.5B-Q4_K_M.json).

## Are the answers right?

A slow second program calculates the same model in double precision, and the tests compare the two, token by token. The results also have to be identical to the last bit, whether the experts are on the SSD or in memory. And I put 40 mistakes into the engine on purpose, one at a time, to see if the tests notice. They found all 40.

`make check` runs the tests with tiny models that it makes itself. `python3 tests/gate.py MODEL.gguf` compares a real model, which takes a few minutes.

## More

- [Design notes](docs/design.md) and a [log](docs/log.md) of what I calculated, tried and measured, both in Japanese
- The name comes from the *rows* of DRAM, and from *hiding*: the SSD could read while the GPU calculates, so that nobody has to wait for it. That part isn't built yet. [SP-MoE](https://arxiv.org/abs/2510.10302) and others do it between a GPU and its host memory.

I wrote Rowhide with Claude, from scratch in C++ and Metal, without MLX or ggml. MIT license. The tokenizer and the block formats of the weights follow llama.cpp, which has the same license (Copyright 2023-2026 The ggml authors).
