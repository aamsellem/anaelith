# Two nodes

A model split over two machines, for engine contributors. This is anaelith's own work (it is not in upstream Basalt) and it is being
built in steps: the first step, the link, is in the tree; the rest of this page is the plan the later steps follow. The single-machine
side it grows from is [several GPUs](multi-gpu.md).

## What it is for

Two Olares Ones joined by a cable hold 48 GB of VRAM and 192 GB of RAM. A layer split over the two lets a model run whose weights do
not fit one machine, with each machine holding the experts of its own layers in VRAM and RAM instead of reading them from disk. The
first target is DeepSeek-V4.1-Flash, which already runs `gpu-mode split` on two cards of one machine.

A plain split has one flaw: a window runs on the first machine, then on the second, so each card waits half the time. The plan ends
with both cards working at once (step 4).

## The roles

`gpu-mode split` on DeepSeek-V4.1-Flash already divides a decode window into two stages that touch one card each
(`decode_batch_stage0`, `decode_batch_stage1`): stage 0 runs the embeddings and layers `0..cut-1` and leaves the window's rows in
page-locked host memory (`hand_off_out`); stage 1 takes them (`hand_off_in`), runs layers `cut..` and the head, and the take and the
draw are served from that card. With two machines each stage is a process:

- **The master** runs stage 1 and everything that reads the logits: the head, sampling, grammar, logit bias, logprobs, the drafter,
  the server and its API. A request never leaves it.
- **The worker** runs stage 0: the embeddings, the n-gram table and the first layers. It serves one thing: given a window's tokens
  and positions, the rows after its last layer. It keeps the KV caches and expert tier of its own layers.

The master is the node with the head because sampling is a conversation with the logits (a row drawn again under a grammar, a
logprob read back), which a link would stretch into several round trips a window.

What crosses, once a window:

| Direction | What | Size |
| --- | --- | --- |
| master to worker | the window's tokens and positions, the count of rows the last window kept | a few hundred bytes |
| worker to master | the rows after layer `cut-1` and their coefficients (`h_handoff_`, `h_coef_`) | rows x 4 x `n_embd` floats, and 24 floats a row |
| worker to master | the drafter's feature rows tapped in the worker's layers | rows x the taps' floats |

A prompt chunk crosses the same way with thousands of rows, which is where the link's bandwidth counts; a decode window is small and
pays for the round trip's wait instead.

Every call that changes a session's state is mirrored: a reset, the rows a window kept (`decode_kept`), a checkpoint saved or
restored, the history, a sleep. The worker applies each to its own layers, so the two halves of a session always agree on a position.

## The link

`platform::NodeLink` (`include/basalt/platform/node_link.hpp`) is one ordered stream of frames between the two processes. A frame is
a 24-byte header (type, sequence number, payload size) and a payload. A sender gives the payload as parts, so rows leave from where
they lie; a receiver reads it into buffers of its own, so rows land in the page-locked memory the next CUDA copy reads. Both ends
exchange a hello (a role and what it holds) and the caller compares them: a master and a worker that disagree on the pack or the cut
refuse to run.

The transport is TCP with `TCP_NODELAY`. `spin_us` keeps a receive polling the socket before it sleeps, which removes the
scheduler's wake-up from a round trip. On Linux there is no hardware RDMA over a Thunderbolt link; Soft-RoCE (`rdma_rxe`) runs over
`thunderbolt_net` and would sit behind the same class if the measured round trip calls for it.

`basalt-link` measures a link with this transport before a model depends on it:

```
worker$ basalt-link serve --bind 10.0.0.2 --port 8092 --spin-us 200
master$ basalt-link probe 10.0.0.2:8092 --spin-us 200
```

It times round trips of a window's shape (64 bytes to 1 MiB up, 64 bytes back) and 16 MiB payloads each way, and prints the
minimum, the median and the 99th percentile. Give both ends the same `--spin-us`: the worker's wait is inside every round trip.

## The steps

1. **The link** (done): `NodeLink`, its loopback test (`node_link_test`, CPU) and `basalt-link`.
2. **A split over the link, one process a stage.** The worker loads layers `0..cut-1` only and the master the rest; the staging
   copies of `hand_off_out` and `hand_off_in` become a frame. The check is that the tokens match `gpu-mode split` in one process.
   The engine can already run both parts of a split on one card (`--diag-gpu-same`, `--diag-gpu-cut`), so the check runs on one
   machine, the two processes talking over the loopback interface.
3. **One RAM expert pool a node.** Today the two cards of a split share one CPU expert pool; each node gets its own, holding its
   layers' experts, sized to that machine's RAM.
4. **Both cards at once.** With several conversations the server already overlaps the stages of different microbatches
   (`SplitPipeJob` in `src/program/serve/batch_round.cpp`), and that carries over. With one conversation the drafter's block is cut
   into two windows: the worker runs stage 0 of the second while the master verifies the first, on the guess that the first is kept
   whole. A guess that fails costs the worker's rows for that window, which were never committed. What this is worth depends on how
   often a window is kept whole, to be measured on one machine before it is built.

## What is not planned

Experts computed on the other machine, or a layer sharded across both: each would cross the link in every layer of every window.
