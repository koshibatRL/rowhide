# Rowhide

Rowhide runs large language models on a MacBook with only a part of the model in memory. The rest stays on the SSD until it's needed. On my M2 Pro with 16&nbsp;GB, it generates 36 tokens per second (decode) with Qwen3-30B-A3B, an 18.6&nbsp;GB file. llama.cpp gets 12 with the same share of the model in memory.

Rowhide is made for mixture-of-experts models. Such a model consists mostly of *experts*, small networks of which each token uses only a few. In Qwen3-30B-A3B, it's 8 of the 128 experts in a layer. The others can wait on the SSD. So far I've tested three models: this one, MiniCPM5-15B-A2.5B and LFM2.5-8B-A1B.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark) and (min-width: 1160px)" srcset="docs/speed-dark.svg">
    <source media="(prefers-color-scheme: dark)" srcset="docs/speed-dark-narrow.svg">
    <source media="(max-width: 1159px)" srcset="docs/speed-light-narrow.svg">
    <img src="docs/speed-light.svg" alt="Decode, in tokens per second, on a MacBook Pro with M2 Pro and 16 GB of memory. Qwen3-30B-A3B, an 18.6 GB file, with 45% of the experts in memory: llama.cpp 12.3, Rowhide 35.9, 2.9 times as fast. MiniCPM5-15B-A2.5B, a 9.1 GB file, with 50% of the experts in memory: llama.cpp 11.0, Rowhide 34.0, 3.1 times as fast. MiniCPM5 with all experts in memory: llama.cpp 66.4, Rowhide 106.1, 1.6 times as fast.">
  </picture>
</p>

In the upper two rows, llama.cpp had almost the same space for experts, and it also read the others from the SSD. From top to bottom, Rowhide needed 9.3, 5.3 and 9.3&nbsp;GB of memory in all. In the first row, llama.cpp needed 12.8. MiniCPM5 would fit into my 16&nbsp;GB, and then it's much faster, as the last row shows. For the middle row I limited the memory on purpose, as if other programs needed it, so llama.cpp couldn't use the copy of the file that macOS keeps in spare memory either.

With only 25% of the experts in memory, Rowhide is about twice as fast, not three times. And reading the first prompt after a start (prefill) can take longer than with llama.cpp: with half of the experts of MiniCPM5, 512 tokens took 2.6 seconds instead of 2.0. [All the numbers](#all-the-numbers) are further down.

## Why it's faster

With half of the experts on the SSD, most of the time goes into waiting for it. The SSD reads about 3.4 GB per second, the memory about 193 GB. Both programs ask for several experts at once, and both keep experts that were used often lately. These are the differences I know of:

- **The GPU runs ahead.** When experts are missing, the GPU goes on without them, up to twelve layers further, as long as the SSD keeps up. What it calculates there is slightly wrong, but good enough to guess which experts these layers will need, so that the SSD can start early. When the missing ones have arrived, the GPU calculates everything again, properly. The answer stays the same to the last bit. With half of the experts of MiniCPM5 in memory, this finds 80% of the missing ones early. In an earlier trial, it found only about half of them, and even that cut a token from 44 ms to 35.
- **Idle memory holds experts.** Rowhide reserves memory for long conversations and for prefill. Until it's needed, it holds experts. With 43% of the experts of Qwen3-30B-A3B and room for 8,192 tokens, as in `chat`, a token after a short question took 27 ms instead of 32.
- **The layers share the space.** An expert that has to go can come from any layer, not only from the one that needs room. In a trial with MiniCPM5 and 75% of its experts in memory, a token took 8% less time than with a fixed number for each layer. With less in memory, it brings little or nothing.
- **The GPU stays awake.** Without work, it slows down within a fraction of a millisecond. So if it still has to wait for the SSD, Rowhide gives it something useless to do. In an older version that didn't run ahead yet, writing with half of the experts took about 1.4 times as long without this. While a CPU core waits for the GPU, it stays awake, too. I haven't measured how much power all this costs.
- **Fewer steps on the GPU.** The GPU loses time between steps, so Rowhide merges small ones into large ones. This helps most when everything is in memory. The code of the steps is faster, too. I worked out both in an earlier project, [dram-per-token](https://github.com/koshibatRL/dram-per-token).
- **The CPU helps with long texts.** While the GPU calculates most of the experts of a layer, the CPU calculates the others, up to 30% of them. In a trial with all experts in memory, 2,048 tokens then took 2.5 seconds instead of 2.9.
- **The SSD reads ahead in long texts.** Both programs can take a long text through the model one layer at a time, so that each expert is read only once. In Rowhide, the SSD already reads the experts of the next layer while the GPU still works on this one.

Most of these ideas aren't new. [SPICE](https://arxiv.org/abs/2608.21240) and [Speculating Experts](https://arxiv.org/abs/2603.19289) guess experts for graphics cards, but they also use some approximate results in the answer. Processors have run ahead like this for a long time while they wait for memory. On servers, [FluxMoE](https://arxiv.org/abs/2604.02715) keeps fewer experts on the graphics cards when the conversations need the room. llama.cpp can lend the memory of prefill to experts, too, but not on a Mac. [MiniMesh](https://arxiv.org/abs/2612.03838) reported before me that the GPU of an M4 slows down without work. [KTransformers](https://github.com/kvcache-ai/ktransformers) and others share the work between the CPU and a separate graphics card, and [FusionML](https://arxiv.org/abs/2607.22785) between the CPU and the GPU of a Mac.

## Try it

You need an Apple silicon Mac and the Xcode command line tools (`xcode-select --install`). It should work from macOS 15 on, but I've only tested 27.

This downloads [LFM2.5-8B-A1B](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF), the smallest of the three models. The file is 5.2&nbsp;GB, and the model has a license of its own. With this model, Rowhide's decode is 1.4 to 2.8 times as fast as that of llama.cpp.

```bash
git clone https://github.com/koshibatRL/rowhide
cd rowhide
make
curl -L -O https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF/resolve/main/LFM2.5-8B-A1B-Q4_K_M.gguf
build/rowhide ask LFM2.5-8B-A1B-Q4_K_M.gguf "Why is the sky blue?"
```

All three models think before they answer, and `ask` shows that, too. It stops after 1,024 tokens at the latest, unless you put another number behind the question.

Rowhide looks at how much memory is free and keeps as many experts there as fit. With all of them, this model needs 5.4&nbsp;GB. To try the SSD anyway, keep only half of them in memory, which needs 3.4&nbsp;GB:

```bash
build/rowhide --share 0.5 ask LFM2.5-8B-A1B-Q4_K_M.gguf "Why is the sky blue?"
```

[Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B-GGUF) is the model that Rowhide is really for, because it doesn't fit into 16&nbsp;GB. The file is 18.6&nbsp;GB:

```bash
curl -L -O https://huggingface.co/Qwen/Qwen3-30B-A3B-GGUF/resolve/main/Qwen3-30B-A3B-Q4_K_M.gguf
build/rowhide ask Qwen3-30B-A3B-Q4_K_M.gguf "Why is the sky blue?" 3000
```

Close other programs first, because the speed depends on how many experts fit. With 45% I get 36 tokens per second, with 25% only 14. Rowhide says which share it keeps.

If your SSD is nearly full, macOS may put such a file into many small gaps. Mine ended up in half a million pieces, and reading 1 MB of it took 1.7 times as long. Rowhide tells you when it finds that, and this repairs it without changing the content. It took 81 seconds. Make sure that a few GB are free, and don't use the file for anything else meanwhile:

```bash
build/rowhide tidy Qwen3-30B-A3B-Q4_K_M.gguf
```

With a second SSD, Rowhide can read from both at once. This is for models whose experts don't all fit into memory. I've only tried it with a copy on the same SSD so far, so I don't know yet if it's faster. Here, `NAME` is the second SSD. The first command copies the model there and checks the copy. It needs as much space as the model. The second command uses the copy:

```bash
build/rowhide copy Qwen3-30B-A3B-Q4_K_M.gguf /Volumes/NAME
build/rowhide --copy /Volumes/NAME/Qwen3-30B-A3B-Q4_K_M.gguf.copy ask Qwen3-30B-A3B-Q4_K_M.gguf "Why is the sky blue?"
```

The answers stay the same. If the copy can't be read any more, Rowhide goes on with the original.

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

Rowhide always picks the most likely token, unless you set a `--temperature`. In `chat` and `serve`, a conversation can have 8,192 tokens, unless you choose another `--context`. `build/rowhide` alone lists the options.

## What it can't do yet

- **Only three models tested:** LFM2.5-8B-A1B, [MiniCPM5-15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF) and [Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B-GGUF), all as Q4_K_M files. Others of the same three kinds may work, but I haven't tried any. There's code for Qwen3 and Llama models without experts, but I've only tried it with tiny ones made of random numbers, and Llama's chat format is still missing.
- **It can't use all of the memory.** With 16 GB, 48% of the experts of Qwen3-30B-A3B is the most that worked well on both days I tried. With more, macOS can run out of memory, and a token then took about twice as long: from 50% on one day, and from 51% on the next. Rowhide never chooses more than 48% by itself, and less for long conversations. I don't know how that is on Macs with more memory.
- **Decode gets slower after a long text.** With MiniCPM5 and all experts in memory, a new token takes about 11 ms after a short text, but 15 ms after 8,000 tokens. llama.cpp slows down as well there, from 15 to 21 ms. (One or two runs each, with an older version, so they don't quite fit the figure.)
- **Only a part of the API:** no tools, no JSON output, no images, no top-p. The server refuses these and says so. At temperature 0, it accepts top-p, because there it changes nothing.
- **One answer at a time.** Other requests wait.
- **It doesn't notice when a model changes.** It reads experts from the file all the time, so don't write over a model while Rowhide uses it.
- **One Mac tested,** an M2 Pro with 16 GB.

## All the numbers

All of this is for one request at a time.

**Decode,** in tokens per second, from the mean time of a token. Rowhide is 1.8 to 2.2 times as fast with 25% of the experts in memory, 2.7 to 3.1 times with 45 to 75%, and 1.4 to 1.6 times with all:

| Model | Experts in memory | llama.cpp | Rowhide |
|---|---|---:|---:|
| Qwen3-30B-A3B | 45% | 12.3 | 35.9 |
| Qwen3-30B-A3B | 25% | 6.2 | 13.9 |
| MiniCPM5-15B-A2.5B | all | 66.4 | 106.1 |
| MiniCPM5-15B-A2.5B | 75% | 25.2 | 68.4 |
| MiniCPM5-15B-A2.5B | 50% | 11.0 | 34.0 |
| MiniCPM5-15B-A2.5B | 25% | 7.4 | 13.5 |
| LFM2.5-8B-A1B | all | 111.0 | 156.4 |
| LFM2.5-8B-A1B | 50% | 18.3 | 50.4 |
| LFM2.5-8B-A1B | 25% | 10.0 | 19.1 |

In both tables, the space is a little larger than the share says: with LFM2.5, it's 57% instead of 50% and 32% instead of 25%, and with the others at most 2 points more. llama.cpp got the same number of bytes for its experts. For decode, Rowhide also used 64 to 78 MB that I didn't count. That's about 2 points more of the experts of LFM2.5, and less than 1 point with the others. With experts on the SSD, llama.cpp still used more memory in all for decode.

**Prefill,** in seconds for a prompt of 2,048 tokens. That's most of the time until the first token of the answer. The first prompt after a start takes Rowhide longer, and with `ask`, every prompt is such a first one. llama.cpp takes about the same for both:

| Model | Experts in memory | llama.cpp | Rowhide, first prompt | Rowhide, later prompts |
|---|---|---:|---:|---:|
| Qwen3-30B-A3B | 45% | 6.7 | 5.3 | 3.5 |
| Qwen3-30B-A3B | 25% | 7.5 | 5.3 | 4.3 |
| MiniCPM5-15B-A2.5B | all | 3.0 | 2.7 | 2.4 |
| MiniCPM5-15B-A2.5B | 50% | 4.3 | 2.9 | 2.5 |
| MiniCPM5-15B-A2.5B | 25% | 4.8 | 3.1 | 2.9 |
| LFM2.5-8B-A1B | all | 1.7 | 1.5 | 1.4 |
| LFM2.5-8B-A1B | 50% | 2.4 | 1.7 | 1.4 |
| LFM2.5-8B-A1B | 25% | 2.9 | 1.6 | 1.4 |

With 512 tokens and half of the experts of MiniCPM5, the first prompt took 2.6 seconds and later ones 1.4, and llama.cpp needed 2.0. I haven't measured 512 tokens with the other two models, nor any prefill with 75%. For 2,048 tokens, Rowhide needs up to 0.5 GB more memory than for decode. After that, each 1,000 tokens need about 0.1 GB more with Qwen3-30B-A3B, and 0.03 GB with MiniCPM5. I haven't compared prompts of more than 2,048 tokens.

## How I measured

For decode, both programs answered the same 12 questions, and wrote 128 tokens each time. Most of these belong to the model's thinking before the answer. For prefill, they got four texts: English, Japanese, C++ and Python. They took turns, and everything ran twice. Both used the same files, and I had repaired the one of Qwen3-30B-A3B with `tidy` before. Both always took the most likely token, without speculative decoding. After a while they write different texts, probably because they round differently: on average, the first 68 to 88 of the 128 tokens were the same. Rowhide's times come from a test command of its own, those of llama.cpp are the ones that `llama-server` reports.

In five cases, llama.cpp was 6 to 12% slower than the day before. I repeated these, and the tables show the run in which it was faster. Two of the five stayed slower. With the times of the day before, the 2.7 to 3.1 times above would be 2.6 to 3.0. The choice also helped Rowhide a little with LFM2.5. The [log](docs/log.md) has both runs.

llama.cpp is b13728 from December 27, 2026, built from source (commit 3aac6b7). With experts on the SSD, it ran with `-cmoe --no-repack --no-warmup` and `--moe-cache-mib` set to the size of Rowhide's space for experts. I also tried a few other settings with Qwen3-30B-A3B, once and with four of the questions, and none was faster. llama.cpp can also choose the size by itself (`--moe-cache-fit`). I haven't measured that.

macOS likes to keep a copy of files in spare memory. When experts were on the SSD, neither program could get them from that copy (for llama.cpp, `LLAMA_MOE_CACHE_DIRECT_IO=1`). For the two models that would fit into memory, that isn't what llama.cpp does by default. With enough spare memory, it should be faster than in my tables then. I haven't measured that. It read 512 tokens at a time by default, too, but I let it read the whole text at once, because that was faster.

`bench/speed.py` repeats the measurement of decode, and with `--read 2048` that of prefill. It needs the path to your `llama-server`, the model, and the shares of the experts to keep in memory:

```bash
python3 bench/speed.py path/to/llama-server Qwen3-30B-A3B-Q4_K_M.gguf 0.45 0.25
```

The tables are from commits d47c934 and a4a1d05, which have the same engine. I haven't measured them again since then, but three things have changed. The GPU code for attention splits its work differently, so the GPU driver takes 0.1 to 0.2 GB less for itself. In smaller trials, a token took between 2% less and 1% more time than before, as long as enough memory was left for macOS. I also rewrote the part that reads from the SSD, so that it can use two SSDs. With one, decode with Qwen3-30B-A3B took between 2% less and 1% more time than before. And I corrected a mistake: because of rounding, MiniCPM5 sometimes got the wrong one of two almost equal experts, in 7 of 4,482 choices in one text.

Every single time behind the tables is in [bench](bench), and those of the runs that they don't use are in [bench/other-runs](bench/other-runs). The times of the day before are in commit 4171124.

## Does it calculate correctly?

A slow second program, also mine, calculates the same model in double precision, and the tests compare the two for some of the tokens, one token at a time. The results also have to be identical to the last bit, whether the experts are on the SSD or in memory. To see if the tests notice mistakes, I put 314 of them into the engine, one at a time. Some got through at first, and I changed the tests until they found each of them. In case I misread how the models work, I also compared the most likely next token with that of llama.cpp, at 20 places for each model. It was the same at all 20 with Qwen3-30B-A3B, at 19 with LFM2.5 and at 18 with MiniCPM5. At the other three, the best two tokens were almost tied in one of the programs.

At a few tokens, the tiny differences that come from rounding grow from layer to layer. There, the tests allow a larger difference. One such token of Qwen3-30B-A3B failed all the same. I found no mistake in the engine, but I can't rule one out. I then made the limit wider, although I had decided before not to. The [log](docs/log.md) says why, and what a separate Claude agent found when it checked that.

`make check` runs the tests with tiny models that it makes itself. `python3 tests/gate.py MODEL.gguf` checks a real model, and needs free space for a quarter of it. With my three, that took 26 to 125 minutes while other tests were running. I did that with slightly older versions. For four texts, each read in three ways, all three models still give the same results, to the last bit.

## More

- [Design notes](docs/design.md) and a [log](docs/log.md) of what I calculated, tried and measured, both in Japanese
- The name comes from the *rows* of DRAM, and from *hiding* the time that the SSD takes behind the calculation. It can't hide all of it: with half of the experts on the SSD, Rowhide still waits for it most of the time.

I wrote Rowhide with Claude, from scratch in C++ and Metal, without MLX or ggml. MIT license. The tokenizer and the block formats of the weights follow llama.cpp, which has the same license (Copyright 2023-2026 The ggml authors).
