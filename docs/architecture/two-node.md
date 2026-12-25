# Two nodes

A model split over two machines, for engine contributors. This is anaelith's own work (it is not in upstream Basalt) and it is being
built in steps: the link and a first split over it are in the tree; the rest of this page says what they do and what follows. The single-machine
side it grows from is [several GPUs](multi-gpu.md).

## What it is for

Two Olares Ones joined by a cable hold 48 GB of VRAM and 192 GB of RAM. A layer split over the two lets a model run whose weights do
not fit one machine, with each machine holding the experts of its own layers in VRAM and RAM instead of reading them from disk. The
first model is Qwen3.8-Flash-Next, which already runs `gpu-mode split` on two cards of one machine and whose 87.6 GB pack does not
fit one One's RAM; DeepSeek-V4.1-Flash is the second ([below](#deepseek-v41-flash)).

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

## DeepSeek-V4.1-Flash

The second model, and the first whose pack one machine cannot hold in memory: STQ-FullLoopCoda is 299 GB, and one Olares One
(24 GB of VRAM, 96 GB of RAM) leaves 9,600 of its 15,360 experts (115 GiB) on the SSD. Its engine (`src/models/deepseek41`)
already splits its layers over two cards of one machine; a two-node run makes each card a process on its own machine.

- `--node-role master|worker` (with `--node-cut 20`, its default here) makes a process plan the layer split and hold one card
  of it: the master card 0 (the embeddings, layers 0 to 19, the DSpark drafter, the server), the worker card 1 (layers 20 to 39,
  the head, the sampling). The worker listens on `--node-listen ADDR:PORT`, the master connects to `--node-peer HOST:PORT`
  (10.0.0.2:8092 when not given). The flags set the environment the model reads (`BASALT_NODE_ROLE`, `BASALT_NODE_CUT`,
  `BASALT_NODE_LISTEN`, `BASALT_NODE_PEER`, `BASALT_NODE_PIPE`), which works alone too. Each loads its own card's tensors and expert tier only: with the cut at 20 every expert of a node's layers
  is in its VRAM or RAM, none on a disk. A node's tier is alone on its machine, so it counts the machine's whole RAM
  (`ExpertTierSpec::ram_whole`) and homes on the card only what RAM cannot hold (`homes_least`): the master's layers sit whole in
  RAM (53.2 GiB) with 107 copies a layer on the card, the worker's larger ones take 80.0 GiB of RAM, 12 homes and 50 copies a
  layer. The worker creates no drafter.
- The cut is 20 and nothing else for now: every layer reads its kv source's compressed caches through device pointers (layers
  2, 8, 14 and 20 own them), and layers 20 to 39 all read layer 20's.
- A decode window is the split pipeline's two stages (`batch_forward_stage0` / `batch_forward_stage1`) with the link between
  them: the master sends the hand-off's staging and the window's tokens, the worker answers with the picks and the rows of the
  drafter's target layers it runs. Several conversations (`--max-running N` on both) go through the server's split pipeline
  unchanged, the master's stage of one overlapping the worker's stage of another. From three conversations on the pipeline
  runs several side by side in one window: their frame (`kNodeBatch`) carries each one's header and parts and the hand-off of
  every row, and the worker leads the batch window on the first one's session, as one machine does.
- A sampled request's drafts are drawn by the master's drafter and go to the worker with their proposals (`NodeWin.n_drawn`):
  the worker's sampler keeps each by min(1, p/q), as on one machine, where it would otherwise compare its own draw with the
  drafter's best guess. On the three prompts at temperature 0.7 and 1.0 the accepted share is the same within the noise
  (62 to 72% on conv either way), so this is for the output's sake: a request without a seed samples as one machine does.
- A prompt is read in chunks on both machines (`node_frames.hpp`, `PrefillNode`): the master sends each chunk's rows once its
  layers are done and takes the chunk's answer only before it sends the next, so its layers of a chunk run while the worker runs
  the chunk before. The prompt skip holds: rows far from the read's end stop at layer 20's compressor on the worker.
- Not there yet: checkpoints and saved cells (a conversation parked for another is read again), logits and log-probabilities on
  the master, a reconnect after the worker restarts.

Measured on two Olares Ones (RTX 5090 Laptop 24 GB, 96 GB of RAM each) over a Thunderbolt 5 cable, greedy, context 16,384:

| | One machine | Two machines |
|---|---:|---:|
| conv, tokens a second | 10.9 | 52.1 |
| struct | 12.3 | 82 |
| prose | 10.5 | 45.5 |
| a 2,000-token prompt | 24.4 s (82 a second) | 5.0 s (399 a second) |
| an 8,000-token prompt | 25.6 s (312 a second) | 7.4 s (1,077 a second) |
| a 14,000-token prompt | not measured | 9.5 s (1,468 a second) |

(Decode: 128 tokens on one machine, 400 on two. The 16 greedy tokens after the 8,000-token prompt are the same on one machine and on two.) Two conversations at once decode 64 to 67 tokens a second in all. Through the HTTP server, with other prompts (300 to 600 tokens each): one conversation 40, two 57 to 59, four 62 to 68 tokens a second in all. The 16 tokens two machines generate after a 2,000-token prompt, forced through one machine, are its picks too (0 of 16 differ).

Where a window's time goes: a node's window is its missed experts divided by what its bus and its CPU pool carry together. On
these machines the pool computes about 1.5 to 1.85 experts a millisecond whatever their count, and a bus copy of one takes 0.16 ms
(PCIe 5.0) to 0.5 ms (4.0), so a two-node run rounds the bus's count of a layer's misses to the nearest instead of down
(`ExpertTierSpec::bus_nearest`, `BASALT_TIER_BUS_NEAREST=0|1` for any run): rounded down, every layer paid one CPU expert.
A layer with one expert left to the CPU costs the pool about 0.6 ms whatever else it holds, so what counts is the layers with
none: the master, with 82% of its lookups on the card and a PCIe 5.0 link, sends almost every miss over the bus (2.6% of its
lookups reach the CPU) and runs its stage of a window in 16.8 ms; the worker (69% on the card, larger experts) takes 29.9 ms.
The second machine's BIOS (1.05) holds its GPU's link at PCIe 4.0 where the first's (1.01) runs 5.0, which is part of that gap.
A node's pool spins for 100 ms before its workers sleep (`BASALT_POOL_SPIN_MS`): its idle gap is the other node's stage, longer
than the default 20 ms.

The lossy routing flags work on both nodes (each biases its own layers' routers towards the experts its card holds):
`--route-prior 0.25` decodes conv at 61.5, struct at 103.8 and prose at 56.5 tokens a second (95% of the master's lookups and 82%
of the worker's then find the card). Forced through 1,200 tokens of the exact run's text, 5.3% of its picks differ, where a
second exact run differs on 1.5 to 2.3% (the tiers' placement moves the rounding). They stay opt-in. On a layer split the head
card's routers read the held-experts table at the model's layer index where its tier counts from 0, so the flags did nothing
past the cut: fixed here, and the same fix serves two cards in one machine.

During a decode window the two cards still take turns. `--node-pipe on|auto` (master) is a trial at overlapping them
inside one conversation: a window of drafts leaves in two parts. Row 0's input is a kept token, so its row is kept whatever comes
back: it goes first, as a window of its own, and the worker runs it while the master runs the drafts' rows (a second window one
position on, held apart like any refused tail: `LayerOps::tentative` covers the one-row case). The second frame is chained: the
worker runs it only when its pick for row 0 is the first draft, and answers at once otherwise. The output is the whole window's.
Measured on the three prompts (400 tokens): 23 to 34% of the windows have their second part skipped and cost 27 ms instead of
44, but a window that is not skipped costs 51 ms, since each part pays a window's fixed time on both nodes (8.5 ms on the master,
10.8 ms on the worker, whatever its rows: the attention is 3.9 ms of the master's). `on` gives struct +5% and conv and prose -8%;
`auto` splits when the drafter's confidence in its first draft is low for the window's length (the confidence is a fair
predictor: 40 to 60% of first drafts under 0.8 are refused, 1 to 9% above) and lands within the noise of the whole windows
(four runs each: conv 52.1 against 53.0, struct 80.5 against 82.6, prose 45.9 against 45.1 tokens a second). Off by default. The drafter reads
the worker's rows of every window, so the master cannot draft ahead of the worker's answer, and what an overlap could give one
conversation is bounded by those fixed times. Two conversations overlap for free (above). `BASALT_LAYER_PROF=1` prints where a
window's time goes by part of a layer.

Where one conversation does overlap the two cards: windows run ahead (`--node-chain`, on by default on a master with
`--max-running 1`). The drafter cannot draft ahead of the worker, but copied text needs no drafter. When a window of drafts
repeats earlier text (its end stands 16 tokens or more earlier in the conversation), the tokens that followed that text are
the likely next window, the one the server's prompt lookup will ask for. The master runs its stage of that window and sends
it, chained, behind the first, while the worker runs the first; when the server asks for that very window its answer is on
its way, and the window after it has left before the answer is read. So while text is copied the worker never waits for the
master. What keeps it exact: the worker runs a chained window only when every draft of the window before it was kept and its
last pick is the chained window's first token (it draws the picks, so it knows), and answers `skipped` otherwise; the
master keeps what a window run ahead changes on its card (`LayerOps::spec_save`: the compressors' carried state, the last
window's rows, the windows' rings, which hold one unanswered window and not two, and its own target rows for the drafter)
and puts it back when the server asks for anything else. After windows run ahead for nothing the next ones wait (2, 4, 8, 16
windows). Measured through the HTTP server, a code edit (a 1,246-token prompt, the module returned with one change, 1,205
tokens): 128 to 132 tokens a second instead of 85 to 87, greedy and at temperature 0.7, the same text; a second edit in the
same conversation the same; the three bench prompts and their sampled runs as before (21 windows run ahead on the struct
prompt, none held).

A prompt's last rows climb the layers past the skip layer in stairs (`prefill.cpp`, both on one machine and on two; `BASALT_PROMPT_STAIRS=0`
turns it off). The rows more than 2,668 positions from a read's end already stopped at layer 20's compressor
(`prefillp::far_below`: a window for each of the 20 layers from it, since a row near the cut reads window rows that were never made
and what it leaves wrong reaches one window further at each layer). So at layer 20 + k the rows before the cut plus k windows hold
nothing a kept row reads: the layer now makes its window rows from there and runs its experts a window later, where the layer
above begins. The rows a read leaves whole are the same ones; the upper layers stop computing about half their rows of a long
prompt's end. Two Ones: 1,200 tokens read in 3.5 s instead of 3.9 to 4.3, 3,000 in 4.8 to 5.0 instead of 5.4 to 5.6, 8,000 in 6.8
to 7.0 instead of 7.3 to 7.4, same tokens after; one One (its experts off the SSD), 3,000 tokens in 28.9 s instead of 35.0. A
chunk's cost on a node is mostly the distinct experts its rows name at each layer, which is why the gain is less than the rows
saved.

A conversation's state is kept whole on the master (`NodeState`, `kNodeTurnSave` / `kNodeTurnRestore` / `kNodeCellsSave` /
`kNodeCellsRestore`). The server's checkpoints and parked conversations work as on one machine: the master's session answers
for both halves. A checkpoint's running state (the windows' rings, the compressors' carried rows) has the worker's half in its
host bytes, read off the link on a save and sent back on a restore; a parked conversation's caches end with the worker's
(layer 20's), fetched the same way. The worker keeps nothing between requests but what it runs. Through the two apps, with one
conversation slot: a 61,100-token conversation is read in 26 s, another conversation takes the slot, and the first one's next
turn starts in 0.3 s (61,112 of its 61,133 tokens taken from the parked state), its answer drawn from the middle of the
document.

A long prompt also keeps a checkpoint inside its last message (`--prompt-cache-every`, the shared server: `kPeriodic`), on
the last 4,096-token edge that leaves 512 tokens for the question, and one every 131,072 tokens: the server used to stop only
at message boundaries, so the same document with another question was read whole again. Only in a read of 32,768 fresh tokens
or more, because a stop costs about 2.2 s (the read's last rows run the worker's layers once more). Measured through the apps,
a 61,099-token document in one message: first read 26.3 to 28.8 s without the stop, 29.4 to 31.0 s with it; the same
document with another question 27.0 to 29.0 s without, 4.2 s with (57,344 tokens taken from the checkpoint), also after an
unrelated conversation took the slot.

Windows run ahead also run when the server holds several conversation slots (`--max-running 2` or more), while one
conversation is alone at work: a session says it is about to use the link (`DsModel::node_enter`), which drops another
session's window run ahead first, and a session runs ahead only after eight link uses in a row of its own. Two slots through
the apps: a code edit alone 170 to 184 t/s with the same text as with one slot, two conversations at once 83 t/s in all.

A conversation of 1,014,260 tokens through the apps: read in 602 s (1,686 tokens/s, seven strides and the stop near the end
included), set aside for another conversation in 1.1 s (930 MiB to the master's RAM, the worker's half over the link), and
back in 0.9 s: its next turn starts after 1.4 s with 1,014,272 of 1,014,293 tokens reused.

Tried on two Olares Ones and left out (2026-12-10):

- **A lighter trunk.** The layers' Q8_0 matrices requantized to Q4_0 at load (3.21 GiB to 1.70 GiB on the master, the same
  on the worker): a chat stays at 62.5 tokens/s against 60 to 62. A window's fixed cost (8.5 ms on the master, 10.8 ms on
  the worker) is the compute of one pass over every dense matrix, not their bytes.
- **Windows of 16 rows** (`kMaxT`, `kAttnMaxTokens`, `kWindowSlots` 144, the grouped output kernel in tiles of 8): the text
  is the same, the copy-heavy request is not faster (89 to 152 tokens/s against 135 to 184 for 8 rows on the same warm cards).
- **A server that does not time a master's windows** (`timed_windows` false): a chat loses 4 % and the copy-heavy request
  gains nothing.
- **Larger chunks for a long read**: a read at the full context already uses 16,384-token chunks, the VRAM tier lent whole.

The first One's card reaches 87 C under this load and its clock falls to 1,620-1,900 MHz (the second One's stays at 64 C and
2,685 MHz): the same copy-heavy request gives 182 tokens/s on a card that has cooled for a minute and 135 to 150 once warm.

What the server asks of a window's rows after the window crosses the link too (`NodeDraw`): a pick drawn again under a
grammar's mask or the script filter's bias, a row's logits, the picks' log probabilities, and the request's logit bias. The
head, its logits and its draws are the worker's; a master that ran those calls on its own card read memory it does not hold
and the engine stopped ("the masked draw failed", then an illegal memory access at the next copy). When a window run ahead
has already taken the head's rows, the worker answers from the rows of the window before, which it set aside as the window
run ahead began (the head's quantized inputs, the sampling, the histories), and the master drops the window run ahead.

Pictures (`--vision` on the master, which runs the encoder): a picture's rows are read as any chunk, with two things said to
the worker. The read opens its side as a text read does (`prefill_embeddings` asks for it), and the chunk frame says the rows
are a picture's (`NodeChunk.pic`): the worker's layers then take no Engram rows for them and route them with the picture
bias, as the master's layers did. The worker closes its side after the picture, as the master does, so that its tier takes
back the memory it lent the read (left open, the windows after a picture ran with no expert on the worker's card: 17
tokens/s in place of 69). Through two Olares Ones with `--vision dynamic` at the full context: a 1200 x 800 card (602
rows) read and described in 3.6 to 5.1 s, a second question on it in 0.6 s, 69 to 72 tokens/s on the thinking load after it.

Speed options measured on two Olares Ones with a thinking load (three agent tasks, effort high, 700 tokens each, the lighter
pack on the worker): exact routing 59 tokens/s; `--route-prior 0.25` on both nodes 69; 0.5 72 to 75; 1.0 73 to 78;
`--draft-experts 64` 60 (more drafts kept, 2.46 tokens a window against 2.2, and as many more expert misses).

A short read (an agent's turn: a tool output of a few hundred tokens) needs about 1.2 GiB of workspaces, which do not fit
beside the VRAM tier's copies once a long read has run and the tier has grown back. The read used to lend the whole tier
(`lend_all`): every expert it touched crossed the bus (26.8 GB/s on the Gen4 card, 47 GB/s on the Gen5 one), and the windows
after it found an empty tier. DeepSeek's copies now sit in 256 MiB segments (`lend_segment`), and a short read borrows only
the room its workspaces need (`ExpertTier::lend`, `Session::borrow_for_short_read`), text or picture. Through the two Ones
at the full context, vision on: a 300-token turn starts after 1.17 to 1.26 s instead of 1.84, an 800-token one after 1.74
to 1.77 s instead of 2.39, and the answer after it runs at 106 to 112 tokens/s instead of 78 on the agent-turn benchmark.
`BASALT_STQ_PROF=1` logs each short read's layers: experts found on the card, experts copied, the bus rate.

A long prompt's far rows cross the link collapsed (`NodeChunk.far`, `BASALT_NODE_FAR=0` sends every row whole). The rows before
the cut stop at layer 20's compressor, the worker's first layer, and all that layer reads of them is their collapse: the four
streams under the master's last pre-mix, 20 KB a token in place of 82. The master makes it (`hc_pre`) and the worker norms it with
its own layer's weight (the collapse and the norm are two kernels where the worker ran one fused: same values up to rounding).
Through the two apps, a 252,866-token prompt is read in 110 s instead of 140, a 12,000-token one in 7.5 s instead of 8.8.

Two packs that differ only in the worker's layers can serve one run (`BASALT_NODE_PACK_ID=NAME` on both nodes, in place of the
pack file's name and size in the hello): the STQ packs share their trunk, drafter and layers 0 to 23, so a master may keep
FullLoopCoda while the worker runs the 1.75 bpw pack, and the pair is the worker's pack.

A guess of a window's experts ahead of the window (`ExpertTier::predict`, `BASALT_NODE_GUESS`, `BASALT_NODE_EARLY`,
`BASALT_NODE_PREFETCH`) is in the tree as a trial: the worker's routers over the rows as the master has them early name 43% of the
experts the window then asks for (77% at the worker's first layer, 25% at its last), which does not yet pay for the copies.

The drafter's experts follow the text (`dspark.cpp`, on by default when the drafter keeps fewer than all its experts;
`BASALT_DSPARK_ADAPT=0` keeps the fixed set). The DSpark drafter has 128 routed experts a stage and keeps 32 of them on the
card (`--draft-experts`), chosen once from a ranking made on English and code. On French prose that set is the wrong one:
measured on two Olares Ones, the model is sure of its next token (0.93 on average) and the drafter's first draft is kept
26 % of the time, 1.3 tokens a window. Every expert's router row now stays on the card (2.6 MB a stage) and routes each
block a second time over all 128; the host counts what that router asks for, older blocks fading, and when an expert the
card does not hold is asked for more than twice as often as the kept expert asked for least, a thread reads its three
matrices from the pack (18.8 MB) and the next block's end queues their copies into that expert's slot, with its router
row and bias. One expert a block at most, so a change of language is followed within a few seconds and costs no window
anything. Only the drafter's proposals change: the rows the model runs, its head and its sampler are the same code on
the same inputs, so a draft is kept exactly when it was kept before, and what comes out has the model's distribution.
(In the apps' settings a seeded reply does not repeat from one run to the next with or without this, the tiers' placement
moving the rounding, so there is no text to compare.) Interleaved twice from a master at 66 C, the lighter pack on the
worker, `--route-prior 0.5`, context 1,048,576: French prose 52.0 to 77.7 tokens/s (1.27 to 2.16 tokens a window),
the thinking load 73.4 to 78.8 (2.20 to 2.46), code 78.6 to 80.8 (2.84 to 3.54). `BASALT_DSPARK_PROF=FILE` writes each
stage's kept experts and what the full routers asked for, every 200 blocks.

A trial that is NOT exact, off unless asked: `BASALT_NODE_TYPICAL=P` on the worker makes a sampled window keep a draft its
row did not draw whenever the model gives that draft a chance of at least P (the sampler's probe returns each row's chance
of its draft; the host then takes the draft for the pick). The reply no longer has the model's distribution: it leans
towards the drafter's tokens wherever the model finds them plausible. It applies to the whole reply (a setting for the
thinking block alone would need the worker to know where that block ends). Measured on the thinking load, interleaved
twice: P = 0.1 gives 80.1 to 86.3 tokens/s on requests without a seed (6.9 % of the draft rows kept by the chance alone)
and 73.3 to 84.6 with a seed (13.6 %); P = 0.3 gives 82.9 and 81.2.

`BASALT_DUO_TRACE=FILE` on both nodes writes an oracle trace (`duo_trace.hpp`, read by `tools/duo_oracle.py`): the best 64
logits of each drafter step and of each head row, to measure offline what a change to the drafts or to the verify rule
would keep before building it.

## Mistral 5 Nano

The third model (`src/models/mistral5`, `node.hpp`, `session_node.cpp`). Mistral 5 Nano's pack (59 GB, MXFP4 experts) fits one
One, but its card holds only 175 of each layer's 512 experts beside the rest of the model, and the CPU's share of the misses
costs about a quarter of a token's time. Split by layers, each card holds the experts of its own layers: 418 of 512 a layer on
the master, 426 on the worker.

- `--node-role master|worker` and `--node-cut M` (the worker's first MoE layer, 15 by default of 28): the master holds the
  embedding and the blocks before the cut (24 of 44), reads pictures and runs the server; the worker the blocks from the cut,
  the readout and head, the sampling and the MTP drafter (whose input is the final state of each row, which then never
  crosses the link). Each node's geometry is its own blocks only, their MoE layers counted from 0, so the caches, the
  DeltaProduct states and the expert tier hold that node's layers alone (`Mistral5Model::node_slice`).
- What crosses is the three residual streams where the cut stands, FP32 ([rows][3][n_embd], 37 KB a row for Nano), after the
  master's last sublayer has written into them. The worker's session runs the master's calls as they come (`node_frame`):
  a decode window (the tokens, the sampling, the histories, the streams; the picks back), a prompt read in pieces of up to
  16,384 rows (the master sends a piece's streams and runs the next piece while the worker runs this one), the drafter's
  chain, the head's other calls (a bias, a draw again under a mask, log probabilities, logits), the cells' growth and trim.
- A checkpoint's running state has the worker's half (its DeltaProduct states, the drafter's last row) in its head bytes; a
  parked conversation has the worker's cells as a second image.
- A worker runs as the engine alone (`basalt --serve`), not under the Python server. `--max-running` (1 unless said) must be the
  same on both nodes: the hellos compare it. More than one: "Two conversations" below.
- A prompt that changed in its middle keeps the rest on both nodes ([changed prompts](changed-prompts.md)): `kNodeCallCellsMove`,
  `CellsOut`, `CellsIn`, `Hold` and `Lost` beside the state's calls. The hellos carry the frames' version (`kNodeProtocol`, 4): a node of
  an older build is refused at the first contact, so both are updated together.
- A read that is no longer wanted ends within a few layers: the master looks between its blocks and while it waits for the worker, and
  sends `kNodeStop`, which the worker looks for between its own (`NodeLink::ready`).

Measured on two Olares Ones over Thunderbolt (context 262,144, `--spec 16`), against the same engine on one One: a Space
Invaders page greedy at 178 to 197 tokens a second against 172; sampled answers at 160 to 170 (prose), 190 to 198 (code) and
139 to 144 (French) against 135, 154 and 129; code edits at 551 to 631 against 450 to 560, the same text; a 90K-token prompt
read in 11.9 s against 14.1, 239K in 33.8 s against 45.2; an agent's next turn after three tool calls resumed with 29
tokens read, 8 of 8. A window takes 4.9 ms on the master, 5.1 ms on the worker and 0.6 ms on the link: the two cards take
turns, which is what remains to gain. Cuts 14 and 16 land within the noise of 15.

## Mistral 5 Flash

The fourth model: the same engine as Nano's (`src/models/mistral5`), wider (5,632 against 3,072, 92 sublayers, 36 MoE layers
of 512 experts of 7,168 x 1,536) and too large for one machine in any form: its release is 258 GB. Two Olares Ones hold it
with its routed experts at about 3 bits a weight.

- **The packs.** `tools/convert/flash_node_pack.py` writes one pack a node from Hugging Face ranges, with no local copy of
  either source: the trunk's routed experts from a GGUF of the model (the Xylolabs IQ3_XXS set: Q3_K for the first four
  layers, IQ3_XXS after), each expert a blob [up | down] cut from its two tensors; every other tensor from Mistral's
  release (BF16 to MXFP8 with one rounding, the release has no FP8 scales of its own), and the MTP block's experts MXFP4 as
  released. Cut 17: the master's pack is 82.7 GiB, the worker's 93.5 GiB, about 35 minutes each. `BASALT_NODE_PACK_ID`
  names the pair in the hellos.
- **What the engine learnt for it**: 32 attention heads (two groups of the 16 the kernel takes, one key and value head), 8
  indexer heads, the router's bias on the logits, the DeltaProduct's log-decay floor, the MTP block without its shortcut,
  expert blobs in a GGUF's types (the native expert kernels on the card, the CPU pool beside it, intermediates of up to
  8,192 values), residual rows of up to 8,192 values, the drafts through the whole draft head (the 2-bit copy stops at
  4,096).
- **The drafter's experts** stay out of the worker's tier (`mtp_experts.hpp`): 128 of its 512 on the card, the others
  nowhere, the set following the drafter's own picks from the pack file. The worker's RAM then holds every expert of its
  trunk (76.4 GiB), so the card's copies can be lent to a prompt.
- **A prompt's experts on MMQ** (`PromptPath::experts_mmq`). MMQ decodes an expert's weights once a launch whatever its
  rows: in chunks of 1,024 rows an expert had 20 rows to its decode and the experts took 96 % of a read. A chunk is now up
  to 8,192 rows and a layer's experts run in slices of 16,384 pairs (the sorted bounds read back to cut them, the FP32
  hidden rows of one slice at a time). A 30K-token prompt: 83 to 115 s before, 19.3 s after (1,550 tokens a second);
  60K in 35 s (1,710). `BASALT_PROMPT_PROF=1` logs a read's time by part.
- **`BASALT_ROUTE_PRIOR=X`** (opt-in, changes the output; both nodes): a decode window's routers pick as if each expert
  the card holds had X more on its logit, the weights staying the router's.

Measured on two Olares Ones (context 65,536, `--spec 4`, greedy): exact, a Space Invaders page at 33 to 35 tokens a
second with 72 % of the lookups on the cards; with a prior of 1, 45 to 51 (58 on a run whose drafts were kept more often)
with 91 to 96 %, and the same answers on 16 checkable questions and 3 tool calls; a prior of 2 loses drafts (42). A
window's time with the experts on the card is the dense weights': each node reads about 6.5 GB of them a window, 3.5 GB
of that the DeltaProduct's input projections (`BASALT_WINDOW_PROF=1`), at about 430 GB/s.

Tried and left out: the copies' shares by layer from the measured misses (72.3 % against 71.3), the MXFP8 window product's
other block shapes, MTP chains of 5 and 7 drafts (2.1 tokens a window either way), a kernel that keeps a card's clock up
between its windows (the clock rises, the window does not move: memory-bound).

### Mistral 5 on two nodes: EXL3 experts and windows run ahead

Flash's routed experts can come from an ExLlamaV3 checkpoint (`flash_node_pack.py --experts-exl3`, Mia-AiLab's 3.0 bpw
mul1 set): each expert's blob is `[up | down | suh_up svh_up 0 0 suh_down svh_down]`, the six fp16 vectors of an EXL3 blob
with the gateless up's in the gate's place. The CPU pool and the GPU grouped call (`exl3_mid_relu2_kernel`) run the up
alone and the squared ReLU with the model's clamp. Two Ones, the same text as the IQ3_XXS set on the checks.

A prompt runs these experts 32 at a time. Three things keep a read of thousands of tokens at the speed of its slowest part:

- **The experts off the card cross through a ring** (`prompt_ring.cpp`) of 320 slots, in the order the batches read them, one layer after
  another and one pass after another. A batch is copied in as soon as the products that read its slots' last holders are launched, so the
  link runs while the dense blocks do. The staging of two whole layers it replaces (up to 7 GiB) left room for chunks of 4,096 or 8,192 rows
  only; a chunk is now a whole piece of 16,384, and each expert is copied in once for all of its rows. The experts only the pack holds are
  read ahead in the same order. `BASALT_PROMPT_RING=N` sets the slots; 0 goes back to whole layers.
- **Both nodes run at once** (`session_node_prompt.cpp`). A piece's rows cross in BF16 (33 KB a row in place of 66) while the master runs the
  next piece; the worker takes a piece in while it runs the one before, and answers that one then. It opens its prompt path when the read
  opens, and copies its first experts in before the first rows arrive.
- **No matrix is rebuilt** (`prefill/exl3_experts.hpp`). An EXL3 matrix is a trellis of codebook values between two Hadamard transforms.
  Undoing the transforms on the weights cost fourteen butterflies a weight, and three times the trellis' bytes to write and read back,
  whatever the rows. The product now decodes the trellis beside the tensor cores, a 128 x 128 block at a time, and the transforms run on the
  rows. A layer of synthetic experts takes 53 ms in place of 122 at 16,384 rows and 16 in place of 86 at 2,048.

`--node-chain` (on by default on a master with one conversation) runs windows ahead as on DeepSeek: when a window's end
stands 16 tokens or more earlier in the conversation, the master runs the window that would follow on the state the
current one leaves when all its rows stay, and sends it behind it. The worker runs it only when every draft of the
window before it was kept and its last pick is the chained window's first token, and answers skipped otherwise. The
master keeps the kept DeltaProduct states and convolutions it had before (about 60 MB) and the window's tokens: when the
worker skips, it puts the states back and records the window again; when the worker ran it and the server asks for
something else, both drop the window run ahead (kNodeChainDrop). `kv_back` lets a window run ahead stay out (backing only).
BASALT_CHAIN_VERIFY=1 runs each window taken again as asked and logs any pick that differs (none on 264 windows).
Flash EXL3, code and text edits (the same text, md5 checked), `--spec 16`:

| | windows run ahead off | on |
|---|---:|---:|
| exact routing | 64 to 82 tokens/s | 110 to 118 |
| route prior 1 | 162 to 188 | 203 to 279 |

445 of 457 windows run ahead were taken. Ordinary decoding is unchanged (Space Invaders 50.7 tokens/s with it on, 48.5 off).

### Mistral 5 on two nodes: two conversations

With `--max-running 2` on both nodes the server's split pipeline runs over the link (`session_node_pair.cpp`): a window's stage 0
is the master's blocks, its stage 1 the exchange with the worker, on a thread of its own, so one conversation's window is on the
master while the other's is on the worker. Every frame names its session, and each node keeps the two sessions' cells, kept states,
records and sampling apart; a window is never shared. The drafts of a window are asked for before the other conversation's window
leaves and made beside it on a second stream. A conversation alone runs as with one slot, windows run ahead included.

A long read (`session_node_read.cpp`) takes seconds a piece on each node. Beside a running conversation both nodes stop between two
blocks of a pass:

- the master runs the windows that are due (`PrefillRequest::windows`, the server's), at most half as long as it has read since the
  last stop, and goes on running them while it waits for the worker's answer to a piece;
- the worker looks for the other conversation's frames, runs them, and waits a little for the next one within the same share. A
  frame that opens another read waits for the pass's end.

The pass's tables point into the expert tier, so these windows leave it alone (`TierExperts::hold`): they read the experts on the
card where the read left them, the pool computes the others, nothing is learned, promoted or refilled, and the prompt path stays
open. Their streams have rows of their own on both nodes. While a window waits for the worker, who may be inside
a block of its own, the master launches the read's next blocks (`Session::read_meanwhile`). A piece's last answer is read at the next
piece (`NodeReadStep::more`), so the worker is on one piece while the master is on the next.

A read with no other conversation at work goes the fast way of one conversation (`session_node_prompt.cpp`): pieces of 16,384 rows, one
crossing the link while the one before runs. The server hands it over a piece at a time, so that a new chat waits for one piece, and
the read stays open on both nodes between those calls (`Session::pf_ahead_`). Whatever else is asked of the link closes it first
(`read_closed`), and the read goes on beside the other conversation's windows from there.

Flash on two Ones (`--spec 16`, route prior 1): two chats write 64 to 72 tokens a second in all where one writes 45 to 47 (1.37
to 1.58 times over four runs, the lowest on a warm evening), each at 65 to 96 % of its speed alone. Beside a 30K-token read a chat's
longest gap goes from 18 s to under a second, a chat that comes during the read has its first token after 6 s where it had it
after 31.

What a read pays for a chat that writes beside it, 30K and 60K tokens (10.0 and 17.0 s alone): 26.5 and 47.7 s in pieces of 8,192 rows, where
every piece copied in the same 9,000 experts for half the rows; 18.9 and 33.6 s in pieces of 16,384; 16.0 and 30.3 s once the worker no
longer waited 60 ms for a window that might come; 14.1 and 24.6 s with the master reading on during its waits. The chat writes at 13 to 19 %
of its speed meanwhile, against 21 to 26 %, for about half the time. The second session costs 122 MiB of the master's card and 127 of the worker's, and about 0.3 GiB of page-locked RAM on
each for its checkpoints; the two share one pool of `--max-context` positions. A lone chat at `--max-running 1` reads and
writes at the speed it had, the same texts (Nano, frozen tier).

Do the two chats stay apart? Random records, a different one for each chat, asked back over six turns with exact routing and a frozen
tier: 84 turns on Flash and the same on Nano, two at once and three over two slots, every text the one the chat writes alone and no
value of another's. The same test on a build that swaps 120 positions' cells between the sessions fails at once (97 values of
the other chats).

## What is not planned

Experts computed on the other machine, or a layer sharded across both: each would cross the link in every layer of every window.

## A fine-tune switched by conversation (`BASALT_LORA`)

`BASALT_LORA=FILE` on both nodes loads a low-rank change of the attentions' projections beside the pack (`src/models/mistral5/lora.cpp`; the file
comes from `tools/convert/mistral5_lora.py`). Each node reads its own blocks' factors, and both say the file's id in their hello, so two
different files refuse each other. A request turns it on or off with `"uncensored": true|false`, at the top level or in
`chat_template_kwargs`; one that does not say gets `BASALT_LORA_DEFAULT` (`on` or `off`, read on the master). The master tells the worker with
`kNodeCallLora` before the conversation's next window or read. Conversations kept in one mode are never taken up in the other.
