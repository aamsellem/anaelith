# Ergo pack

Built from an Ergo GGUF (`general.architecture = ergo`) by [ergo_gguf.py](../../tools/convert/ergo_gguf.py), which
`convert.py --gguf` runs on such a file. Nothing is rounded: every tensor keeps the GGUF's own blocks.

- `experts` and `experts.layout`: the routed experts of each mixture-of-experts layer, one blob per expert in the order
  `[up | down]` (the experts have no gate), each in the GGUF's type (IQ2_XXS up and IQ2_XXS or Q2_K down in the
  Compact release). `experts.layout` is a header line, then one `layer up_type d_type offset blob_bytes n_expert` line
  per layer: the layers were pruned to different expert counts.
- `gguf`: every other tensor in the GGUF's names and types (Q8_0 attention, dense layer, embedding and head; Q4_K
  shared expert; BF16 router; F32 norms, residual scales, per-expert norms and router biases), and the GGUF's
  metadata with its types, the chat template included.
- `tokenizer/*` and `meta`: the tokenizer and the metadata (arrays past 64 items are cut in `meta`; the `gguf`
  section keeps them whole).
