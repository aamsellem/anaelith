# Two nodes

A model split over two machines, for engine contributors. This is anaelith's own work (it is not in upstream Basalt) and it is being
built in steps: the link and a first split over it are in the tree; the rest of this page says what they do and what follows. The single-machine
side it grows from is [several GPUs](multi-gpu.md).

## What it is for

Two Olares Ones joined by a cable hold 48 GB of VRAM and 192 GB of RAM. A layer split over the two lets a model run whose weights do
not fit one machine, with each machine holding the experts of its own layers in VRAM and RAM instead of reading them from disk. The
first model is Qwen3.8-Flash-Next, which already runs `gpu-mode split` on two cards of one machine and whose 87.6 GB pack does not
fit one One's RAM; DeepSeek-V4.1-Flash is to follow.

A plain split has one flaw: a window runs on the first machine, then on the second, so each card waits half the time. The plan ends
with both cards working at once (step 4).

## The roles

Flash-Next's split gives each stage its own verifier (`core::Verifier`, `set_stage`), chained with `set_next`: the first stage's
`run` and `commit` continue into the next, and the head's calls are forwarded to the last. With two machines each stage is a
process, and the first stage's verifier takes a `core::StageRemote` (`set_remote`) where a chain in one process takes `set_next`.

- **The master** (`--node-role master --node-peer HOST:PORT --node-cut L`) runs the first stage and everything that drives a
  request: the embeddings, layers `0..L-1`, the MTP drafter and the server with its API. It loads as a split's main card does.
- **The worker** (`--node-role worker --node-listen ADDR:PORT --node-cut L`) runs layers `L..`, the head and the sampling. It is the
  same engine with its one card as a later stage's, and serves its verifier to one master at a time in place of the server.

Both say the pack, the cut and the shape in their hellos and refuse a run whose halves differ.

With `--node-back ADDR:PORT` on both (the master's address to listen on, the worker's to connect to), the worker's
answers come back on a second connection that the worker opens to the master. Each direction's bulk is then received by
the node it goes to, which is what two nodes inside pods need: an Olares app receives a TCP stream on an exposed port
through Envoy on the host at full size, but a stream opened from a pod comes back into it in packets cut to the pod
network's MTU (1,480 bytes), which the Thunderbolt driver handles one at a time on the CPU (about 0.5 GB/s against
2.6 host to host). Without it, one connection carries both directions.

A window is one round trip (`serve/node_stage.hpp`):

| Direction | What | Size |
| --- | --- | --- |
| master to worker | the window's tokens, its sampling and penalty rows | a few hundred bytes |
| master to worker | the hand-off the first stage wrote: per row the residual, the last layer's pending write and its inject | rows x 12804 floats (51 KB a row) |
| worker to master | the head's picks and a sampled window's kept lists | a few hundred bytes |
| worker to master | each row's residual after the last layer, which the drafter reads | rows x 10240 floats (41 KB a row) |

A commit is a message with no answer: the worker runs every message in order, and a commit that fails there is the error of the next
answer. The head's other calls (a logit bias, a row drawn again under a grammar, log probabilities, a row's logits) are a round
trip each.

## What runs today

On one RTX 5090 Laptop, a master and a worker on the same card (Qwen3.8-FN-UD-IQ3_XXS, cut 24, every expert on the CPU pool so
that no card's tier changes a rounding) give the single engine's output token for token:

- greedy decoding over the three bench prompts, 300 tokens each;
- prompts read through the prompt path, including a 6025-token prompt in three chunks (read in the single engine's time);
- a conversation that goes on (its first 97 tokens reused, the rest read);
- sampled requests (temperature, top_p, top_k 40, 200 and none, min_p, the three penalties, a seed) and their logprobs;
- through `basalt serve`, 21 API requests (chat, streaming, thinking, turns of a conversation, a 4200-token conversation that goes on, tool calls
  auto, required and named, a JSON schema and `json_object`, a grammar that forces what the model would not say (rows drawn again, greedy and
  sampled), logprobs, stop words, completions, the Anthropic route) identical to the single engine's;
- each node's experts in its own RAM (`--resident-experts`: a node copies only its layers' experts, 19.8 GiB on the worker and 19.1 GiB on the
  master for the 87.6 GB pack), identical again.

A prompt chunk crosses as a window does, with more rows: the first stage's rows up (4 x `n_embd` FP32 floats a token), the rows
after the last layer back for the drafter's K/V. The master sends chunk i once the worker has answered chunk i-1, so the worker
reads one chunk while the master reads the next one's first layers (`Prefill::tail_send`, `tail_wait`, `run_handed`).

The auto prompt chunk stops at 8,192 tokens on a two-node run: one chunk of the whole prompt leaves nothing to overlap.
Two Olares Ones over Thunderbolt (Qwen3.8-FN-UD-IQ3_XXS, cut 24, `--resident-experts`), a prompt read warm, nothing
reused:

| Prompt | One machine | Two, one chunk | Two, chunks of 8,192 |
| --- | ---: | ---: | ---: |
| 16,672 tokens | 3.57 s | 4.45 s | 3.32 to 3.57 s |
| 49,966 tokens | 10.9 to 11.5 s | | 8.6 to 8.8 s |

Its limits, each forced or refused at start:

- several conversations (`--max-running N`, the same on both nodes: the hellos compare it) take turns. Each one's
  window is a solo window on its slot's session, which the master names to the worker ahead of it in a slot message
  with no answer. Two conversations at once give the text each gives alone (two Olares Ones, every expert on the CPU
  pool, no prompt cache: 2 x 400 tokens, twice), and with 8.6K-token prompts read through the prompt path and the
  prompt cache on, each finds the code hidden in its own document. A batch window does not cross the link yet, so the
  conversations share one stream's speed (two at once: about 150 tokens a second in all, against 186 for one);
- no parking or cells: the checkpoint holds both halves' running state (the worker's rows travel to the master on a save and back on a
  restore), but a parked conversation would need the worker's cells too, so one that returns after another is read again (its tokens
  then differ from a restored one's at rounding, as any conversation read again does);
- no control vector, no fast adaptive rounds, no elastic K/V;
- the drafter is the MTP, as in any split;
- every kernel is loaded at start (`ModelAdapter::eager_kernels`): a worker's first wide-sampled window would otherwise load
  the exact head's module inside the window's begin and wait on itself.

Not run yet: two machines (the speeds above are one card's, shared by both processes, and say nothing of two), a logit bias, a
grammar's resampled rows, pictures.

## The link

`platform::NodeLink` (`include/basalt/platform/node_link.hpp`) is one ordered stream of frames between the two processes. A frame is
a 24-byte header (type, sequence number, payload size) and a payload. A sender gives the payload as parts, so rows leave from where
they lie; a receiver reads it into buffers of its own, so rows land in the page-locked memory the next CUDA copy reads. Both ends
exchange a hello (a role and what it holds) and the caller compares them: a master and a worker that disagree on the pack or the cut
refuse to run.

The transport is TCP with `TCP_NODELAY`. `spin_us` keeps a receive polling the socket before it sleeps, which removes the
scheduler's wake-up from a round trip. On Linux there is no hardware RDMA over a Thunderbolt link; Soft-RoCE (`rdma_rxe`) runs over
`thunderbolt_net` and would sit behind the same class if the measured round trip calls for it.

`anaelink` measures a link with this transport before a model depends on it:

```
worker$ anaelink serve --bind 10.0.0.2 --port 8092 --spin-us 200
master$ anaelink probe 10.0.0.2:8092 --spin-us 200
```

It times round trips of a window's shape (64 bytes to 1 MiB up, 64 bytes back) and 16 MiB payloads each way, and prints the
minimum, the median and the 99th percentile. Give both ends the same `--spin-us`: the worker's wait is inside every round trip.

## The steps

1. **The link** (done): `NodeLink`, its loopback test (`node_link_test`, CPU) and `anaelink`.
2. **A split over the link, one process a stage** (done on one card, above: windows and the prompt path). Next: two machines, a
   session's two halves saved and restored together, slots, a smaller row on the link (the rows are full FP32 values, not BF16 ones, so a BF16 row would change the bits; a lossless packing is to be measured).
3. **One RAM expert pool a node** (done). Each node is a whole engine, so it has its own pool and its own share of the profile, and its
   RAM copy is sized to its own layers' experts.
4. **Both cards at once.** The windows of two chains of verifiers can overlap (`Verifier::run_pair`: the first stage runs the next
   window on a guess while the second verifies this one, and a failed guess restores the first stage's state). The functions exist
   and nothing calls them yet. What the overlap is worth depends on how often a window is kept whole: the master's log line counts it
   (`kept whole`), 45% of the windows over three greedy prompts at seven drafts (4.3 rows a window, 3.3 kept). A missed guess costs the
   first stage's rewind, so that figure is the one to weigh against the link's round trip once two machines run.

## What is not planned

Experts computed on the other machine, or a layer sharded across both: each would cross the link in every layer of every window.
