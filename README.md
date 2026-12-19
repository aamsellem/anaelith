# anaelith

**Frontier-scale models on a laptop GPU. And on two of them, models no single machine can hold.**

anaelith is a local inference engine for large mixture-of-experts models on NVIDIA Blackwell. It was built and tuned,
benchmark after benchmark, on one machine: the Olares One, a mini PC with an RTX 5090 Laptop GPU (24 GB), a Core Ultra 9
275HX and 96 GB of DDR5. A 95-billion-parameter model writes code there at 172 tokens/s. Two of them joined by a single
Thunderbolt cable run a 299 GB model at 51 to 69 tokens/s.

| On the Olares One | Speed |
|---|---|
| **Qwen4-35B-A3B**, code | **453 tokens/s** |
| Qwen4-35B-A3B, 200,000 tokens into a conversation | 163 to 190 tokens/s |
| **Mistral 5 Nano** (NemoChonk, 95B), long code answer | **172 tokens/s** |
| Mistral 5 Nano, editing a file | 450 to 560 tokens/s |
| Mistral 5 Nano, reading a 239,000-token prompt | 45 s |
| Qwen3.8-27B, 242,000 tokens into a conversation | 77 tokens/s (8.2 reading the whole cache) |
| **DeepSeek-V4.1-Flash** (299 GB) on **two** Ones, chat | **51 to 69 tokens/s** (11 on one) |
| DeepSeek-V4.1-Flash on two Ones, a one-million-token conversation | set aside and resumed in 1.4 s |

Every number on this page was measured on that hardware, through the API a client sees. How: [at the end](#how-we-measure).

## Contents

- [Why anaelith](#why-anaelith)
- [Mistral 5, from day one](#mistral-5-from-day-one)
- [Two machines, one model](#two-machines-one-model)
- [Long conversations on a 24 GB card](#long-conversations-on-a-24-gb-card)
- [Speed that comes from the text itself](#speed-that-comes-from-the-text-itself)
- [One click on an Olares One](#one-click-on-an-olares-one)
- [Build from source](#build-from-source)
- [How we measure](#how-we-measure)

## Why anaelith

- **Big models, small card.** Experts live where they fit: the most used on the GPU, the rest in RAM, computed by the CPU
  in their stored format. Nothing streams from the SSD while a model runs. A 24 GB card with 96 GB of RAM serves 35- to
  95-billion-parameter models at more than 150 tokens/s.
- **Two machines, one model.** A model too big for one box is split by layers over two, joined by Thunderbolt. Each
  machine holds its own half in its own VRAM and RAM, and the server behaves exactly as on one machine.
- **Context that holds.** 256K tokens by default on the Market apps, up to a million on DeepSeek, with a speed that stays
  high deep into the conversation.
- **Speculative decoding everywhere.** The models' own MTP drafters, DFlash 2 block drafters, and drafts copied straight
  from the conversation in windows of up to 16 tokens.
- **Drop-in API.** OpenAI and Anthropic endpoints, streaming, tool calls, reasoning effort, images on the models that
  read them.
- **Measured, not promised.** Each change ships with its numbers on the target machine, and what did not pay off is
  written down too ([docs/one-notes.md](docs/one-notes.md)).

## Mistral 5, from day one

Mistral 5 Nano and Mistral 5 Flash (NemoChonk) came out on December 17, 2026. anaelith ran Nano on the Olares One that
evening, and Flash, 422 billion parameters, on two Ones two days later.

**Mistral 5 Nano** (95B, 7B active) on one Olares One:

| | |
|---|---:|
| Long code answer | **172 tokens/s** |
| Editing a file (drafts copied from the context) | **450 to 560 tokens/s** |
| Reading a 239,000-token prompt | 45 s |
| Context | 256K by default, up to 1M |
| Images, tool calls, reasoning effort | yes |

On two Ones (preview): 178 to 197 tokens/s, file edits at 551 to 631, the 239,000-token prompt in 34 s.

**Mistral 5 Flash** (422B, 24B active) on two Ones, in progress: 3-bit experts split over the two machines, prompts read
at 1,000 to 1,700 tokens/s, all 16 checkable answers and 3 tool calls right on our test set.

Mistral 5 Nano Uncensored is one click away on the [Olares One market](#one-click-on-an-olares-one).

## Two machines, one model

Two Olares Ones joined by a Thunderbolt 5 cable: 48 GB of VRAM and 192 GB of RAM.

```
        first One (master)                           second One (worker)
  API, embeddings, first half of the layers <----->  second half, head, sampling, drafter
        24 GB VRAM, 96 GB RAM            Thunderbolt       24 GB VRAM, 96 GB RAM
```

**DeepSeek-V4.1-Flash**, a 299 GB pack, exact routing:

| | One One | Two Ones |
|---|---:|---:|
| Chat | 10.9 tokens/s | **51 to 54** |
| Structured output | 12.3 | **82 to 84** |
| Prose | 10.5 | 45 to 47 |
| Returning a file with one small change | | **128 to 132** |
| Reading an 8,000-token prompt | 25.6 s | 6 to 7 s |

With a lighter pack on the worker: chat 63 to 69, structured output 110 to 112, the file edit 184 to 191 tokens/s.

A conversation of a million tokens stays usable: read in 602 s, decoded at 40 to 49 tokens/s, and resumed in 1.4 s
after another conversation took the slot.

**Mistral 5 Nano** on two Ones (preview): 178 to 197 tokens/s on the same long code answer, file edits at 551 to 631, a
239,000-token prompt read in 34 s, with the same text as on one machine.

**Mistral 5 Flash**, 422 billion parameters, on two Ones (in progress): it runs today, with 3-bit experts and prompts
read at 1,550 to 1,720 tokens/s.

What makes it fast:

- **Both cards busy at once.** When the text repeats something the conversation holds, the master starts the next
  window while the worker finishes the current one. The file edit goes from 85 to 130 tokens/s.
- **Prompts that cross the link once**, in chunks, with the rows far from the end collapsed before they travel.
- **State kept whole on the master.** Checkpoints and parked conversations carry the worker's half, so the prompt cache
  works as on one machine.

Details: [docs/architecture/two-node.md](docs/architecture/two-node.md).

## Long conversations on a 24 GB card

- **`--kv-select N`.** The card keeps the recent tokens of each attention layer, the rest of the cache stays in RAM, and
  each window reads only the blocks its queries score highest. Qwen3.8-27B at 242,000 tokens: from 8.2 to 77 tokens/s.
- **Qwen4 keeps its speed.** When the conversation's cache pushes experts out of VRAM, the engine switches to its
  device-planned path: 181 to 221 tokens/s after 64,000 tokens, 163 to 190 after 200,000.
- **Checkpoints inside a long message** (`--prompt-cache-every`). A second question on the same 61,000-token document
  starts after 4.2 s instead of 27 s.

## Speed that comes from the text itself

- **Drafts copied from the conversation.** Code edits and rewrites mostly repeat what is already there. anaelith proposes
  the rest of the passage as a draft and verifies up to 16 tokens in one pass: Mistral 5 Nano edits files at 450 to
  560 tokens/s, with the same text, byte for byte.
- **A faster DFlash 2 drafter for Qwen4.** Its draft pass went from 2.35 ms to 1.2 ms: greedy code from 460 to 518
  tokens/s, same text.
- **A control vector a request can switch.** `--control-vector-scaled FILE:SCALE` steers the model, and a request turns
  it off with `"uncensored": false`: one running model, both behaviours.
- **Tuned for hybrid Intel CPUs.** The engine reads the 275HX's performance and efficiency cores and sizes its CPU pool to
  match, and its waiting threads sleep lightly so the GPU keeps more of the shared power budget.
- **Tool calls that survive quoted markup.** A model editing a chat template writes tool-call tags as text: the parser and
  the grammar follow them. 30 of 40 multi-turn edits right, against 15 before.

## One click on an Olares One

anaelith ships as ready-made Olares apps in its own market source,
[olares-one-market](https://github.com/aamsellem/olares-one-market). In Olares, open Market, Settings, Add source, and
paste:

```
https://orales-one-market.aamsellem.workers.dev
```

Each app downloads its model, starts the engine with settings measured on the One, and registers the model with Olares
Router so that every other app (agents, chat, coding tools) can call it. Qwen4-35B-A3B, Qwen4 Uncensored, Mistral 5 Nano
Uncensored, Qwen3.8-27B, and DeepSeek-V4.1-Flash on two Ones are all there.

## Build from source

Linux x86-64 with AVX2 or Windows x64, a Blackwell GPU with CUDA 13, CMake 3.24+, GCC 13+, Python 3.10+.

```sh
git clone https://github.com/aamsellem/anaelith && cd anaelith
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
pip install -r requirements.txt
```

The server speaks the OpenAI and Anthropic APIs on 127.0.0.1. Running a model, the two-machine mode and every setting:
[docs/building.md](docs/building.md), [docs/models](docs/models/index.md),
[docs/configuration](docs/configuration/index.md), [docs/architecture/two-node.md](docs/architecture/two-node.md).

Branches: `one` is the default; each `one-0NN` branch is a release of the Olares apps.

## How we measure

Decode speed with the engine's benchmark tool on fixed fixtures (`conv` and `prose` sampled, `struct` greedy), and
requests against the running server for everything that involves a prompt, a conversation or two machines. Speeds count
what the client sees.

The One's GPU runs at its thermal limit under load: a warm card loses 15 to 25 % against a cool one. Two settings are
therefore compared in one session, in a balanced order (A B B A), on cards in the same state.

## License

MIT, see [LICENSE](LICENSE). Third-party notices: [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES). Models and packs keep
their own licences.
