# Prompts that change in their middle

A client often sends a long conversation again with something changed far from its end: the clock in the system prompt, an old tool
result dropped, a file sent again in its new version. A prefix cache keeps what comes before the change and reads everything after it.
For Mistral 5 Nano, Muse Glimmer 1.5 and Qwen4-35B-A3B, `BASALT_SPLICE=N` keeps the stretches of `N` tokens or more that did not change (2048 is a good
value; unset, nothing below applies).

## Why these models

The long memory of Nano and Muse holds no position: Nano's sparse attention rows, and the 13 global layers of Muse. A token's cells mean the same
wherever the token now stands, so they can move. What does hold a place is small: Nano's recurrent state (30 MiB) and Muse's window rings
(41 MiB, whose keys turn by the distance they move).

Qwen4-35B-A3B's does, in its 10 sparse-attention layers, but a turn undoes it: see [Qwen4-35B-A3B](#qwen4-35b-a3b).

## What happens

1. The new prompt is compared with the conversation in the slot, with the idle slots' and with those parked in RAM (`splice_plan.hpp`).
   Each way to the first token is priced in seconds; the cheapest one runs.
2. The kept cells move on the card (20 ms for 200K tokens).
3. Each changed message is read whole in its place, after a short run-up that brings a running state there. Longer messages are read
   for 128 tokens past the change.
4. The state at the end is one the conversation had inside the last kept stretch, never one that has read a question or a reply the
   prompt does not hold.
5. While no request waits, the conversation is read again in place, a second's worth at a time. At the end its memory is a whole read's.

## Qwen4-35B-A3B

Three things move when the changed passage is not as long as it was (one card, `--kv int8`, DFlash 2 or no drafter):

- **The cells.** A value moves as it is. A key is rotated by its position in its first 64 of 256 values: these turn by the distance and
  are rounded to INT8 again.
- **The pooled indexer rows**, one a block of four cells, by which the attention chooses the 512 blocks it reads. A distance of whole
  blocks turns them. Any other puts a block's border elsewhere, and no row on the card holds the new block's four cells. So every prompt
  read leaves each cell's own indexer key in RAM (INT8, 1.3 KB a token over the 10 layers, page-locked, `BASALT_SPLICE_KEYS_MIB` in all,
  1024), and the rows are pooled again from those: the rows a read at the new place would write (cosine above 0.9998). The cells of a
  reply, and of a conversation back from RAM, have no key of their own and take their old row's.
- **The running state** (63 MiB): 30 Gated DeltaNet layers, the n-gram convolution, the indexer's open block. It holds no position, but
  it shapes every key and value more, and for longer, than Nano's does: a passage read behind another place's state differs from a whole
  read's for some thousand tokens. A long read therefore leaves a state every 16,384 tokens (12 at most) and a changed passage is read on
  from the last one before it; where there is none, behind a run-up of 3,072 tokens.

A read in the middle would spoil one thing past its own end: the pooled row of the block it stops in, which is a spare while the position
stands there. That row, and the 64 cells after the read, are put aside and back (`ModelSession::keep_cells`).

On an RTX 5090 Laptop, NVFP4 pack, the first token after a change, joined against read whole:

| changed | joined | whole | right, joined | right, whole |
|---|---:|---:|---:|---:|
| the clock in the system prompt, 210,000 tokens | 0.09 s | 13.4 s | 16/16 | 16/16 |
| three old files cleared | 1.1 s | 12.5 s | 16/16 | 16/16 |
| 16 files replaced at once | 7.8 s | 12.4 s | 32/33 | 33/33 |
| an agent's session, 45 turns (median; all) | 0.40 s; 25 s | 5.2 s; 189 s | 45/45 | 45/45 |
| 60 edits in a row of 1 to 3 values, 199,000 tokens, asked after 1, 10, 30 and 60 (two series) | 0.9 to 1.5 s, 3.0 at most | 12.7 s | 271/281 | 276/283 |

The last line is the hardest case: near-identical names, no pause in which the conversation could be read again at rest. Reading a long
prompt costs 1.2 % more with the option on (the states along the way and the keys).

## On two machines

A Mistral 5 model split over two nodes ([two nodes](two-node.md)) keeps a changed conversation the same way, `BASALT_SPLICE` set on the
master. Each step is a call of the master's session that the worker carries out on its own layers and the drafter's: the cells move (the
worker's first, so a refusal there leaves both as they were), the run-up's cells are saved and put back with the worker's half behind the
master's, the state set down or saved has both halves, and the prompt path stays open on both between short reads. A failure on either
side leaves the conversation unknown on both, and the prompt is read from what comes before the change.

For Mistral 5 Flash opening a read costs about 1.7 s (each layer's chosen experts cross the link on one machine after the other) where
Nano takes 0.25 s, so its rules differ (`ModelSession::splice_costs`): the short reads made only for a state stay within the 256 rows
that go row by row, a stretch between two changes stays only when it pays for a second read, a long read does not stop along its way for
states, and the read at rest goes 16,384 tokens at a time. A request that arrives stops that read within a few layers on either machine.

Flash on two Olares Ones, conversations of about 40,000 tokens (EXL3 experts, route prior 1, `--ram-reserve-mib 14336` on the master),
the first token after a change, joined against read whole in the same run, and the right answers after it:

| changed | joined | whole | right, joined | right, whole |
|---|---:|---:|---:|---:|
| the clock in the system prompt | 0.43 s | 31.8 s | 12/12 | 12/12 |
| an old file cleared | 2.2 s | 30.4 s | 12/12 | 12/12 |
| two files replaced | 8.6 s | 30.3 s | 9/9 | 9/9 |
| 20 values that later notes rely on (before routed reads) | 10.4 s | 31.7 s | 19/20 | 19/20 |
| two edits a turn, one in the last file, 5 turns | 8.1 to 12.9 s | 30.7 to 31.0 s | 15/15 | 15/15 |

What a message removed from the conversation said can still be answered until the read at rest is over: in one run Flash gave a deleted
name when asked at once, and no longer did after it (42 s for 40,000 tokens).
The master needs more RAM than without it: the states along a conversation (63 MiB each, both halves) and a parked copy of it.

## What is approximate, and for how long

Kept cells and the end state were computed with the old text before them. A reply can therefore differ from the one a whole read gives
until step 5 has finished. The engine bounds this:

- a changed instruction or tool in the system prompt is always read whole; only clocks and identifiers may change there;
- a memory that has read more tokens that are gone than half the prompt is read whole;
- a system prompt's state made this way never serves another chat;
- with the disk tier on, nothing is spliced (its files do not carry the mark).

`BASALT_SPLICE_REST=S` waits S seconds after a request before step 5 (2; 0 turns it off). `BASALT_SPLICE_GAIN` is the least number of seconds
a splice must save (1). `BASALT_SPLICE_OPEN=S` sets, for measurements, the seconds opening a read costs in place of the model's own figure.

## Prior work

The composition of such states is known: HYPIC (2607.01299), LinearKV (2608.11231), CacheBlocks (2609.35427) for Gated DeltaNet models, and
2609.17983, 2610.17338 and 2606.17107 on edits in a cached context.
