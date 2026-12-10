# anaelith

anaelith is a local inference engine for large mixture-of-experts models on NVIDIA Blackwell GPUs. It is a fork of
[Basalt](https://github.com/jesdga95/basalt), worked on and measured on the Olares One: a mini PC with an RTX 5090 Laptop
GPU (24 GB), a Core Ultra 9 275HX and 96 GB of DDR5.

The fork follows upstream closely and adds what a machine of that size needs: more context on a 24 GB card, faster drafts,
and one model split over two machines joined by a Thunderbolt cable.

| On the Olares One | Speed |
|---|---|
| Qwen4-35B-A3B, code | 453 tokens/s |
| Qwen4-35B-A3B, 200,000 tokens into a conversation | 185 tokens/s |
| Qwen3.8-27B, 242,000 tokens into a conversation | 77 tokens/s (8 before `--kv-select`) |
| DeepSeek-V4.1-Flash on **two** Ones, chat | 51 to 69 tokens/s depending on the pack (11 on one One) |
| DeepSeek-V4.1-Flash on two Ones, a conversation of one million tokens | set aside and resumed in 1.4 s |

Every figure on this page was measured on that hardware. The method is at the [end](#how-things-are-measured).

## Contents

- [What the fork adds](#what-the-fork-adds)
- [Two machines, one model](#two-machines-one-model)
- [Build and run](#build-and-run)
- [On an Olares One](#on-an-olares-one)
- [How things are measured](#how-things-are-measured)
- [Tried and not kept](#tried-and-not-kept)
- [Branches and releases](#branches-and-releases)

## What the fork adds

Everything else is Basalt as upstream wrote it: the models, the `.basalt` packs, the server with its OpenAI and Anthropic
APIs, the flags, and the documentation under [docs](docs). The binaries keep the name `basalt`.

### One model on two machines

A model whose weights do not fit one machine runs on two, each holding half of the layers and their experts in its own VRAM
and RAM. DeepSeek-V4.1-Flash (a 299 GB pack) goes from 11 tokens/s on one One to 51 to 54 on two. See
[below](#two-machines-one-model) and [docs/architecture/two-node.md](docs/architecture/two-node.md).

### Long conversations on a 24 GB card

- **`--kv-select N`** (Qwen3.6 and Qwen3.8 dense models). The card keeps the recent tokens of each attention layer, the rest
  of the cache stays in RAM, and each window reads only the N blocks its queries score highest. Qwen3.8-27B at 242,000
  tokens: 8.2 tokens/s reading the whole cache, 77 with `--kv-select 32`, the prompt read at the same speed. A known limit:
  on free text continuation, a small budget can make the model copy a passage it read earlier, so the Olares app pairs the
  selection with a large resident window. Notes: [docs/precision/qwen38-27b.md](docs/precision/qwen38-27b.md).
- **Qwen4 keeps its speed deep into a conversation.** Once the conversation's cache pushes experts out of VRAM, the engine
  switches to its device-planned path. After 64,000 tokens: 181 to 221 tokens/s. After 200,000: 163 to 190.
- **A checkpoint inside a long message** (`--prompt-cache-every`). The server used to keep a prompt's state only at message
  boundaries, so a document pasted in one message was read again for every new question. A second question on the same
  61,000-token document now starts after 4.2 s where it took 27 s.

### Faster drafts

The DFlash 2 drafter of Qwen4 was profiled and its draft pass cut from 2.35 ms to 1.2 ms (FP8 matrices rounded once at
load, a lighter head). Greedy code went from 460 to 518 tokens/s with the same text. Upstream has since moved the same way,
and the fork tracks it.

### A control vector a request can switch

`--control-vector-scaled FILE:SCALE` adds a control vector (llama.cpp's GGUF format) to the residual stream. A request turns
it off with `"uncensored": false` or `"control_vector": false`, also accepted inside `chat_template_kwargs`, so one running
model serves both behaviours.

### Fixes for this kind of machine

- **Hybrid Intel processors on Linux.** x86 kernels do not publish `cpu_capacity`, so upstream counted a 275HX as one class
  of cores and started 23 workers. The fork reads the kernel's two hybrid PMUs and gets 15. Measured on upstream 0.3.3:
  149 to 164 tokens/s greedy.
- **Tool calls that quote tool-call markup.** A model that edits a chat template writes tags as argument text. The parser
  and the grammar now follow the quoted tags. On 40 two-turn edit sequences: 15 right with upstream's parser, 30 with the
  fork's parser and grammar.
- **Waiting threads that sleep lightly** (`--exp umwait=2`, `--exp host_tpause=1`). The processor draws 11 W less during
  decode, and the GPU, which shares its cooler, takes part of it back.

The measurements behind these three are in [docs/one-notes.md](docs/one-notes.md).

## Two machines, one model

Two Olares Ones joined by a Thunderbolt 5 cable hold 48 GB of VRAM and 192 GB of RAM.

```
        first One (master)                           second One (worker)
  API, embeddings, drafter, layers 0-19  <-------->  layers 20-39, head, sampling
        24 GB VRAM, 96 GB RAM            Thunderbolt       24 GB VRAM, 96 GB RAM
```

The master runs the server and the first half of the layers. The worker runs the second half and picks the tokens. Each
machine loads only the experts of its own layers, so nothing is read from the SSD while the model runs.

DeepSeek-V4.1-Flash, pack `STQ-FullLoopCoda` (299 GB) on both machines, exact routing:

| | One One | Two Ones |
|---|---:|---:|
| Chat | 10.9 tokens/s | 51 to 54 |
| Structured output | 12.3 | 82 to 84 |
| Prose | 10.5 | 45 to 47 |
| Returning a file with one small change | | 128 to 132 |
| Reading an 8,000-token prompt | 25.6 s | 6 to 7 s |

With the lighter `STQ-1.75bpw-Q8Trunk` pack on the worker only (the first 24 layers of the two packs are the same): chat
63 to 69, structured output 110 to 112, prose 55 to 57, the file edit 184 to 191.

A long conversation stays usable:

| | |
|---|---|
| Reading 253,000 tokens | 110 s |
| Reading 1,014,260 tokens | 602 s |
| Decoding at that depth | 40 to 49 tokens/s |
| The same conversation after another one took the slot | resumes in 1.4 s |

What makes it work:

- **Both cards busy at once.** While the worker finishes a window, the master already runs the next one when the text
  repeats something the conversation holds (`--node-chain`, on by default). That takes the file edit from 85 to 130
  tokens/s.
- **A prompt read in chunks that cross the link once.** The rows far from the prompt's end cross collapsed, since the
  worker's layers only read them through one compressed cache.
- **State kept whole on the master.** A checkpoint or a conversation set aside carries the worker's half, fetched over
  the link, so the server's prompt cache works as on one machine.

Start the worker, then the master:

```sh
# second machine
bin/basalt --serve --model PACK --max-context 1048576 --max-running 1 \
    --node-role worker --node-listen 0.0.0.0:8092

# first machine
bin/basalt serve PACK --port 8080 --max-context 1048576 --max-running 1 \
    --node-role master --node-peer 10.0.0.2:8092
```

Both must name the same context and the same number of conversations. When the two machines run two packs that differ
only in the worker's layers, set `BASALT_NODE_PACK_ID` to the same value on both.

## Build and run

The requirements are upstream's ([building](docs/building.md), [platforms](docs/platforms.md)): Linux x86-64 with AVX2 or
Windows x64, a Blackwell GPU with CUDA 13, CMake 3.24+, GCC 13+, Python 3.10+.

```sh
git clone https://github.com/aamsellem/anaelith && cd anaelith
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j                  # bin/basalt, bin/basalt-bench, bin/basalt-probe, bin/basalt-vision
                                        # one model only: -DBASALT_MODELS=qwen4exp, deepseek41 or qwen35
pip install -r requirements.txt
```

The fork publishes no release archives. Upstream's packs are on [Hugging Face](https://huggingface.co/jesdga); the model
guides under [docs/models](docs/models/index.md) say which pack each model takes.

On a 24 GB card with 96 GB of RAM:

```sh
hf download jesdga/Qwen3.8-Flash-Next-Basalt Qwen3.8-FN-UD-IQ3_XXS.basalt --local-dir models
bin/basalt serve models/Qwen3.8-FN-UD-IQ3_XXS.basalt --port 8080 --max-context 65536 --kv int8 \
    --resident-budget-gib 48 --ram-reserve-mib 12288
```

The server listens on 127.0.0.1 and speaks the OpenAI and Anthropic APIs. Every setting is in
[docs/configuration](docs/configuration/index.md).

## On an Olares One

The engine is packaged as Olares apps in a separate market source,
[olares-one-market](https://github.com/aamsellem/olares-one-market). Add
`https://orales-one-market.aamsellem.workers.dev` under Market, Settings, Add source. Each app downloads its pack, starts
the engine with settings measured on the One, and registers the model with Olares Router so that the other apps can call
it. The image is `aamsellem/basalt:<version>-cuda13` on Docker Hub.

## How things are measured

`bin/basalt-bench --model PACK -t conv,struct,prose -r N -o json --logs DIR -- FLAGS --decode-timing` for the engine alone,
and requests against the running server for everything that involves a prompt, a conversation or two machines. `conv` and
`prose` are sampled and differ from run to run. `struct` is greedy and gives the same tokens every time, so a small
difference can be read on it.

The GPU of a One sits at its thermal limit under load. Between a card that has cooled for a minute and a warm one, the
same request loses 15 to 25 % of its speed. Two settings are therefore compared in one session in a balanced order
(A B B A), on cards in the same state. The two-machine figures above were taken on cool cards; warm, the file edit gives
135 to 150 tokens/s.

Speeds on prompts and conversations go through the server and count what the client sees.

## Tried and not kept

Each of these was built and measured before it was dropped.

- **A lighter trunk for DeepSeek.** The layers' 8-bit matrices requantized to 4 bits: half the bytes, the same speed. A
  window's fixed cost is compute, and the bytes do not set it.
- **Windows of 16 rows** in place of 8 on two machines: the same text, no gain.
- **A window sent in two parts**, so that the worker starts on the first row while the master runs the others: a quarter
  of the windows get shorter, and each part pays the window's fixed cost again.
- **Guessing the experts a layer will route**, to bring them to the card early. The best of three predictors finds 43 % of
  them.
- **A locked GPU clock, fewer workers, the pool on the efficient cores, huge pages under the experts, the VRAM tier ranked
  across layers.** The details and the numbers are in [docs/one-notes.md](docs/one-notes.md#tried-and-not-kept).

More on the two-machine trials: [docs/architecture/two-node.md](docs/architecture/two-node.md).

## Branches and releases

- `one`: the default branch.
- `one-0NN`: one branch a release of the Olares apps. Each starts from the one before it with upstream's `main` merged
  in.
- `main`: upstream's `main` as it was when the fork was made, unchanged.
- Changes that make sense for every Basalt user go upstream as pull requests.

## Credits

- [Basalt](https://github.com/jesdga95/basalt) (MIT): the engine this repository forks. Its own credits are in
  [its README](https://github.com/jesdga95/basalt#credits) and in [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
- [Strata](https://github.com/Niko1221/Strata) (MIT): the project Basalt forks.
- [BasinKV](https://github.com/zellige-ai/basinkv) (Apache 2.0): the block selection `--kv-select` is ported from.
- The model authors, and the authors of the packs the figures above use. Their packs carry the models' own licences.

## License

MIT, see [LICENSE](LICENSE).
