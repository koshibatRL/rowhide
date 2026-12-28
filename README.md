# Rowhide

Rowhide runs large language models on a MacBook, and the model doesn't have to fit into memory.

MiniCPM5-15B-A2.5B is a 9.1 GB file. On my M2 Pro with 16 GB, Rowhide can keep half of the model's experts in memory, read the others from the SSD when a token needs them, and still write 22 tokens per second. llama.cpp writes 11 if it may keep as many experts.

| Experts in memory | Memory of Rowhide | llama.cpp | Rowhide |
|---|---|---|---|
| all | 9.2 GB | 68 tokens/s | 105 tokens/s |
| half | 5.1 GB | 11 | 22 |
| a quarter | 3.0 GB | 7 | 11 |

That's the speed of writing an answer, one token after the other, without speculative decoding.

This works for mixture-of-experts models. They consist mostly of experts, and each token uses only a few of them, in MiniCPM5 16 of 160 per layer.

I wrote it from scratch in C++ and Metal, without MLX or ggml. It's young. Two models run so far, and a lot is missing (see below).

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

To keep only a part of the experts in memory, say how much:

```bash
build/rowhide --share 0.5 ask MiniCPM5-15B-A2.5B-Q4_K_M.gguf "Why is the sky blue?"
```

## What's missing

- Other models. Anything but these two is refused.
- Sampling. It always takes the most likely word.
- Conversations. You ask one question and get one answer.
- Fast reading. The prompt goes in one token at a time, about as fast as the answer comes out. A long document takes minutes.
- A server, and a way to use it from other programs.

## Why it's faster

Most of the time goes into waiting for the SSD. It reads about 3.3 GB per second here, the memory 193. So Rowhide asks the SSD for several experts at once, and keeps those in memory that were used most in the recent text.

One thing surprised me. While the GPU waits for the SSD, it has nothing to do, and within a millisecond it slows down. The next layer then takes twice as long. So Rowhide gives it some useless work in the meantime. [MiniMesh](https://arxiv.org/abs/2612.03838) had found the same before.

With all experts in memory, there is no SSD to wait for. There the gain comes from merging small steps on the GPU, which I worked out in [dram-per-token](https://github.com/koshibatRL/dram-per-token), my measurements of how this MacBook uses its memory.

What I want to build next is in the name: hide the reads of the rows behind the calculation. If something can guess early which experts the next layers need, the SSD can fetch them while the GPU is still busy. By my estimate, that would save about a third of the time per token with half of the experts, if the guesses are good. Others have done this between a GPU and its host memory, for example [SP-MoE](https://arxiv.org/abs/2510.10302).

## Can I trust the answers?

The numbers are checked against a slow second program that calculates the same model in double precision. With a part of the experts on the SSD, the results have to be the same down to the last bit. To see whether these tests would notice a mistake, I put 29 mistakes into the engine on purpose, and they have to find each one.

`make check` runs the short tests. `make gate` compares the real models and takes about four minutes.

The measurements in the table come from `bench/speed.py`: 12 questions, 128 tokens each, both programs in turn. The llama.cpp is b13728 from December 27, 2026, with its cache for experts set to the same size and reading directly from the SSD.

The [design notes](docs/design.md) are in Japanese. MIT license. The tokenizer follows the one in llama.cpp (MIT, The ggml authors).
