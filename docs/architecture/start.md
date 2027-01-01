# What a start does first

A start used to do its work in a row: plan, read every weight, prepare, answer. Most of that order is not needed. This page says what
runs beside what, and what an answer waits for.

Measured on an Olares One (RTX 5090 Laptop 24 GB, 96 GB of RAM, one PCIe 4 SSD), from a model on the disk to the first word of a short
question, before and after: Qwen4-35B-A3B 15.9 s and 8.2, NemoChonk Nano 15.5 and 10.7, Muse Glimmer 8.1 and 6.3.

## The drive

- **The card's share is read in the file's order** (`src/core/loader.cpp`). An expert cache is planned hottest first; read in that order,
  the same drive gives 4.8 GB/s instead of 6.6.
- **Short pieces get more workers**, so the drive always has enough asked of it.
- **What the system's cache holds is taken from there**, piece by piece (`platform::pread_cached`).

## Qwen4 (`qwen4exp`)

- **Every expert is read beside the plan** (`FileExpertSource::read_ahead`). Where the RAM copy will hold all of them, its layout is known
  from the first second, and planning leaves the drive idle for three. The plan takes that copy when its own layout is the same one, and the
  card is filled from it over PCIe; any other plan drops it and reads as before. Until it is taken, its RAM counts as available
  (`platform::PassingHostBytes`), so the plan sizes what it would have sized. `BASALT_EXPERTS_AHEAD=0` turns it off.
- **The n-gram table is read behind the start** (`RamTable::read_behind`). A token reads sixteen rows of a table of 10.7 GiB. Rows asked
  for before the table is whole are read from the file, each into its place. `BASALT_TABLE_BEHIND=0` turns it off.
- **The image encoder, the sine table and cuBLAS are prepared beside the plan.**
- **When a request waits for the start** (`BASALT_START_WAITED=1`, set by the server), the kernels of long prompts are left to the first long
  prompt.

## Nano (`mistral5`, one card)

- **It answers before its experts are all in RAM** (`ExpertTierSpec::early`, `src/core/expert_tier_early.cpp`). The start reads the experts
  the card takes copies of, the most routed ones. The others follow, the more routed first. Each has a state; whoever needs one that is not
  there yet reads it at once. A long prompt goes over every expert and waits for the whole tier. The first seconds of writing are slower.
  Not on two nodes. `BASALT_EARLY=0` turns it off.

## Between two models

`serve/read_ahead.py` reads the next model's file while the last one leaves the card, for a model that fits the card whole. The two others
keep the drive busy by themselves, and were slower to start with it. `BASALT_READ_AHEAD=0` turns it off.
