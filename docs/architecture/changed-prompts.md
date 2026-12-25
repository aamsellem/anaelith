# Prompts that change in their middle

A client often sends a long conversation again with something changed far from its end: the clock in the system prompt, an old tool
result dropped, a file sent again in its new version. A prefix cache keeps what comes before the change and reads everything after it.
For Mistral 5 Nano and Muse Glimmer 1.5, `BASALT_SPLICE=N` keeps the stretches of `N` tokens or more that did not change (2048 is a good
value; unset, nothing below applies).

## Why these two models

Their long memory holds no position: Nano's sparse attention rows, and the 13 global layers of Muse. A token's cells mean the same
wherever the token now stands, so they can move. What does hold a place is small: Nano's recurrent state (30 MiB) and Muse's window rings
(41 MiB, whose keys turn by the distance they move).

## What happens

1. The new prompt is compared with the conversation in the slot, with the idle slots' and with those parked in RAM (`splice_plan.hpp`).
   Each way to the first token is priced in seconds; the cheapest one runs.
2. The kept cells move on the card (20 ms for 200K tokens).
3. Each changed message is read whole in its place, after a short run-up that brings a running state there. Longer messages are read
   for 128 tokens past the change.
4. The state at the end is one the conversation had inside the last kept stretch, never one that has read a question or a reply the
   prompt does not hold.
5. While no request waits, the conversation is read again in place, a second's worth at a time. At the end its memory is a whole read's.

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
