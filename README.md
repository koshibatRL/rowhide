# Rowhide

Rowhide runs large language models on a MacBook with only a part of the model in memory. The rest stays on the SSD until it's needed. With MiniCPM5 on my M2 Pro, it writes answers 1.4 to 2 times as fast as llama.cpp. So far it runs two models, MiniCPM5-15B-A2.5B and LFM2.5-8B-A1B.

It's made for mixture-of-experts models. Such a model consists mostly of *experts*, small networks of which each token uses only a few. In MiniCPM5, it's 16 of the 160 experts in a layer. The others can wait on the SSD.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark) and (min-width: 1160px)" srcset="docs/speed-dark.svg">
    <source media="(prefers-color-scheme: dark)" srcset="docs/speed-dark-narrow.svg">
    <source media="(max-width: 1159px)" srcset="docs/speed-light-narrow.svg">
    <img src="docs/speed-light.svg" alt="Tokens per second while writing an answer with MiniCPM5-15B-A2.5B, a 9.1 GB file, on a MacBook Pro with M2 Pro. With all experts in memory, Rowhide uses 9.2 GB: llama.cpp 67.7, Rowhide 105.1, 1.6 times as fast. With half of them in memory and half on the SSD, 5.3 GB: llama.cpp 11.3, Rowhide 23.0, 2.0 times as fast. With a quarter in memory and the rest on the SSD, 3.2 GB: llama.cpp 7.5, Rowhide 10.6, 1.4 times as fast.">
  </picture>
</p>

In the lower two rows, llama.cpp had the same space for experts, and it also read the others from the SSD. With three quarters of the experts in memory, which isn't in the figure, llama.cpp wrote 24 tokens per second and Rowhide 46. If a model fits into memory, that's always fastest. The SSD helps when it doesn't fit, or when other programs need the memory. MiniCPM5 would fit into my 16&nbsp;GB. I limited the memory on purpose, and I haven't run a model yet that is too large for it.

The figure is only about writing the answer. Before that, the model has to read the question, and with a long text that takes a while, too. These are the seconds for 2,048 tokens:

| Experts in memory | llama.cpp | Rowhide |
|---|---|---|
| all | 3.0 | 2.5 |
| half | 4.3 | 2.7 |
| a quarter | 4.8 | 2.9 |

These are averages of four texts. The first text after a start takes Rowhide longer, and with `ask`, every text is such a first one. With 512 tokens, llama.cpp was faster there: with half of the experts in memory, Rowhide needed 2.9 seconds for the first text and 1.4 for each of the others, and llama.cpp about 1.9 for each. For 2,048 tokens, Rowhide needs up to 0.5 GB more memory than in the figure, and for longer texts a little more. I haven't compared the time for reading more than 2,048 tokens.

## Why it's faster

Writing with half of the experts on the SSD is mostly waiting for it. The SSD reads about 3.3 GB per second, the memory about 193 GB. Both programs ask for several experts at once, and both keep the ones that were used most lately. These are the differences I know of:

- **The GPU runs ahead.** When experts are missing, the GPU doesn't stop. It goes on without them, up to six layers further. What it calculates there is wrong, but not by much, so it tells which experts these layers will probably need, and the SSD reads them early. As soon as the missing ones have arrived, the GPU calculates everything again, properly. The answer stays the same to the last bit. In a trial with half of the experts in memory, half of the experts that would have been missing were found this way, and a token took 35 ms instead of 44. Guessing experts isn't new: [SPICE](https://arxiv.org/abs/2608.21240) and [Speculating Experts](https://arxiv.org/abs/2603.19289) do it for graphics cards, but they also use some approximate results in the answer. Processors have run ahead like this for a long time while they wait for memory.
- **The GPU stays awake.** Without work, it slows down within a fraction of a millisecond. So if it still has to wait for the SSD, Rowhide gives it something useless to do. Before the GPU could run ahead, writing with half of the experts took about 1.4 times as long without this. [MiniMesh](https://arxiv.org/abs/2612.03838) had reported something similar on an M4.
- **Experts go straight to their place.** llama.cpp reads them into a buffer first and copies them from there. I haven't measured what this brings.
- **Fewer steps on the GPU.** The GPU loses time between steps, so Rowhide merges small ones into large ones. This helps most when everything is in memory. The code of the steps is faster, too. I worked out both in an earlier project, [dram-per-token](https://github.com/koshibatRL/dram-per-token).
- **The CPU helps with long texts.** While the GPU calculates most of the experts of a layer, the CPU calculates the others, up to 30% of them. In a trial with all experts in memory, 2,048 tokens then took 2.5 seconds instead of 2.9. It wouldn't bring much for writing. Even with everything in memory, writing is mostly fetching weights from there, and in a test the CPU and the GPU together did that only 6% faster than the GPU alone. [KTransformers](https://github.com/kvcache-ai/ktransformers) and others did this before on computers with a separate graphics card, and [FusionML](https://arxiv.org/abs/2607.22785) shares matrices between the CPU and the GPU of a Mac.
- **The SSD reads ahead in long texts.** Both programs can take a long text through the model one layer at a time, so that each expert is read only once. In Rowhide, the SSD already reads the experts of the next layer while the GPU still works on this one.
- **A CPU core stays awake as well,** while it waits for the GPU. In my earlier project, the same trick made llama.cpp 6% faster and cost about 3 watts.

## Try it

You need an Apple silicon Mac and the Xcode command line tools (`xcode-select --install`). It should work from macOS 15 on, but I've only tested 27.

This downloads [LFM2.5-8B-A1B](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF), the smaller model, not the one in the figure. The file is 5.2&nbsp;GB, and the model has a license of its own. Rowhide gains less with this model: it writes 1.2 to 1.45 times as fast as llama.cpp.

```bash
git clone https://github.com/koshibatRL/rowhide
cd rowhide
make
curl -L -O https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF/resolve/main/LFM2.5-8B-A1B-Q4_K_M.gguf
build/rowhide ask LFM2.5-8B-A1B-Q4_K_M.gguf "Why is the sky blue?"
```

Rowhide looks at how much memory is free and keeps as many experts there as fit. With all of them, this model needs 5.4&nbsp;GB. To try the SSD anyway, keep only half of them in memory, which needs 3.4&nbsp;GB:

```bash
build/rowhide --share 0.5 ask LFM2.5-8B-A1B-Q4_K_M.gguf "Why is the sky blue?"
```

For a conversation, use `chat`. It reads one question per line and remembers the ones before:

```bash
build/rowhide chat LFM2.5-8B-A1B-Q4_K_M.gguf
```

Other programs can use the model through `serve`. It speaks a part of OpenAI's API at `http://127.0.0.1:8080/v1`, and only programs on the same Mac can reach it:

```bash
build/rowhide serve LFM2.5-8B-A1B-Q4_K_M.gguf
```

After a restart, `chat` and `serve` have to read a long text again. With `--keep`, they read only the end of it, because they save what the model remembers in `~/Library/Caches/rowhide`, here up to 10&nbsp;GB. Your texts are in these files, so Rowhide only writes them if you ask for it.

```bash
build/rowhide --keep 10 serve LFM2.5-8B-A1B-Q4_K_M.gguf
```

Rowhide always picks the most likely token, unless you set a `--temperature`. `ask` stops after 1,024 tokens at the latest, or after the number that you put behind the question. In `chat` and `serve`, a conversation can have 8,192 tokens, unless you choose another `--context`. `build/rowhide` alone lists the options.

## What it can't do yet

- **Two models only:** LFM2.5-8B-A1B and [MiniCPM5-15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF), both as Q4_K_M files. There's code for Qwen3 and Llama models, but I've only tried it with tiny ones made of random numbers, and Llama's chat format is still missing.
- **Writing gets slower after a long text.** With MiniCPM5 and all experts in memory, a new token takes about 11 ms after a short text, but 15 ms after 8,000 tokens. llama.cpp slows down as well there, from 15 to 21 ms.
- **Only a part of the API:** no tools, no JSON output, no images, no top-p. The server refuses these and says so. Only top-p is accepted at temperature 0, where it changes nothing.
- **One answer at a time.** Other requests wait.
- **One Mac tested,** an M2 Pro with 16 GB.

## How I measured

For writing, both programs answered the same 12 questions, and each answer was 128 tokens long. For reading, they got four texts: English, Japanese, C++ and Python. They took turns, and everything ran twice. llama.cpp is b13728 from December 27, 2026, with `--moe-cache-mib` set to the size of Rowhide's space for experts. I didn't measure how much memory it used in all. Both always took the most likely token, without speculative decoding.

macOS likes to keep a copy of files in spare memory. When experts were on the SSD, neither program could get them from that copy.

llama.cpp reads 512 tokens at a time unless you change it. I let it read the whole text at once, because that was faster.

`python3 bench/speed.py LLAMA_SERVER MODEL.gguf` repeats the measurement for writing, and with `--read 2048` the one for reading. The first argument is the path to your `llama-server`. Its results are in [bench](bench): the times for writing with [MiniCPM5](bench/MiniCPM5-15B-A2.5B-Q4_K_M.json) and [LFM2.5](bench/LFM2.5-8B-A1B-Q4_K_M.json), and those for reading [2,048](bench/MiniCPM5-15B-A2.5B-Q4_K_M-read-2048.json) and [512 tokens](bench/MiniCPM5-15B-A2.5B-Q4_K_M-read-512.json).

The times after 8,000 tokens come from a separate trial with a slightly older version, only one or two runs each. They are in the [log](docs/log.md), which is in Japanese.

## Does it calculate correctly?

A slow second program, also mine, calculates the same model in double precision, and the tests compare the two at some of the tokens, each on its own. The results also have to be identical to the last bit, whether the experts are on the SSD or in memory. To see if the tests notice mistakes, I put 159 into the engine, one at a time. Some got through at first, and I changed the tests until they found each of them. In case I misread how the models work, I also compared the most likely next token with that of llama.cpp, at 20 places for each model. It was the same at all 20 with LFM2.5 and at 19 with MiniCPM5.

`make check` runs the tests with tiny models that it makes itself. `python3 tests/gate.py MODEL.gguf` compares a real model, which can take half an hour.

## More

- [Design notes](docs/design.md) and a [log](docs/log.md) of what I calculated, tried and measured, both in Japanese
- The name comes from the *rows* of DRAM, and from *hiding* the time that the SSD takes behind the calculation. It can't hide all of it: when Rowhide writes, it still waits for the SSD most of the time.

I wrote Rowhide with Claude, from scratch in C++ and Metal, without MLX or ggml. MIT license. The tokenizer and the block formats of the weights follow llama.cpp, which has the same license (Copyright 2023-2026 The ggml authors).
