# Rowhide

Rowhide runs large language models on a MacBook, and a part of the model can stay on the SSD.

MiniCPM5-15B-A2.5B is a 9.1 GB file. On my M2 Pro, Rowhide can keep half of the model's experts in memory, read the others from the SSD when a token needs them, and still write 22 tokens per second. llama.cpp writes 11 if it may keep as many experts.

| Experts in memory | Memory of Rowhide | llama.cpp | Rowhide | |
|---|---|---|---|---|
| all | 9.2 GB | 67.8 tokens/s | 105.2 tokens/s | 1.55 times |
| half | 5.1 GB | 11.2 | 22.5 | 2.01 times |
| a quarter | 3.0 GB | 7.5 | 10.7 | 1.44 times |

That's the speed of writing an answer, one token after the other, without speculative decoding.

This model would fit into my 16 GB. I limited the memory to see what happens when a model doesn't, and I haven't run a larger one yet. llama.cpp got space for the same number of experts (I didn't measure its memory in all), and it had to read from the SSD, not from the copy of the file that macOS likes to keep in spare memory.

This works for mixture-of-experts models. They consist mostly of experts, and each token uses only a few of them, in MiniCPM5 16 of 160 per layer.

I wrote it with Claude, from scratch in C++ and Metal, without MLX or ggml. It's young. Two models run so far, and a lot is missing (see below).

## Try it

You need an Apple silicon Mac and the Xcode command line tools. I've only tested it on that one M2 Pro, with macOS 27.

```bash
git clone https://github.com/koshibatRL/rowhide
cd rowhide
make
curl -L -O https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF/resolve/main/LFM2.5-8B-A1B-Q4_K_M.gguf
build/rowhide ask LFM2.5-8B-A1B-Q4_K_M.gguf "Why is the sky blue?"
```

That's a 5.2 GB download, and the model has its own license. The other one that works is [MiniCPM5-15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF), also as Q4_K_M.

Rowhide looks at how much memory is free and keeps as many experts there as fit. If you want another share, say so, for example `--share 0.5`.

`chat` remembers what you said before, one question per line:

```bash
build/rowhide chat LFM2.5-8B-A1B-Q4_K_M.gguf
```

`serve` is for other programs. It speaks a part of OpenAI's API at `http://127.0.0.1:8080/v1`, and only programs on the same Mac can reach it:

```bash
build/rowhide serve LFM2.5-8B-A1B-Q4_K_M.gguf
```

It always takes the most likely token, unless you give it a `--temperature`. `build/rowhide` without anything else lists the options.

With `--keep 10`, `chat` and `serve` write what the model remembers of long texts to `~/Library/Caches/rowhide`, up to 10 GB, and go on with them after a restart instead of reading them again. These files contain your texts, so nothing is kept unless you ask for it.

## What's missing

- Other models. Anything but these two is refused.
- Many parts of the API: tools, JSON output, images, top-p. The server refuses what it can't do and says so.
- More than one answer at a time. Requests wait for each other.

## Why it's faster

Most of the time goes into waiting for the SSD. In my trials it read about 3.3 GB per second, while the memory reads 193. So Rowhide asks the SSD for several experts at once, and keeps those in memory that were used most in the recent text.

One thing surprised me. While the GPU waits for the SSD, it has nothing to do, and it slows down. In my trials the next layer then took about twice as long. So Rowhide gives it some useless work in the meantime. [MiniMesh](https://arxiv.org/abs/2612.03838) had reported something similar on an M4.

With all experts in memory, there is no SSD to wait for. There the gain comes from merging small steps on the GPU, which I worked out in [dram-per-token](https://github.com/koshibatRL/dram-per-token), my measurements of how this MacBook uses its memory.

The name comes from the rows of DRAM, and from an idea that isn't built yet: hide the reads behind the calculation. If something can guess early which experts the next layers need, the SSD can fetch them while the GPU is still busy. It would take good guesses, though, and my first simple try found only 38% of the missing experts. [SP-MoE](https://arxiv.org/abs/2510.10302) and others do this between a GPU and its host memory.

## Can I trust the answers?

The numbers are checked against a slow second program that calculates the same model in double precision. With a part of the experts on the SSD, the results have to be the same down to the last bit. To see whether the tests would notice a mistake, I put 40 mistakes into the engine on purpose, one at a time, and they noticed each of them. (An earlier version of this page said so about 29. A review then showed that one of them got through, and that others were missing.)

`make check` runs the tests with tiny models that it makes itself, in about a minute. `python3 tests/gate.py MODEL.gguf` does the comparison with a real one, which takes a few minutes.

The measurements in the table come from `bench/speed.py`: 12 questions, 128 tokens each, both programs in turn. The llama.cpp is b13728 from December 27, 2026, with its cache for experts set to the same size and reading directly from the SSD.

The [design notes](docs/design.md) and the [log](docs/log.md) of what I calculated, tried and measured are in Japanese.

MIT license. The tokenizer and the block formats of the weights follow llama.cpp, which has the same license (Copyright 2023-2026 The ggml authors).
