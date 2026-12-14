# Ergo 1.0

Architecture id `ergo` (Amazon Ergo). 64 blocks of hidden 8,192: the first dense (a ReLU^2 MLP 32,768 wide), the others
mixture-of-experts layers pruned to 97 to 256 experts each, 8 routed a token and one shared expert 8,192 wide. The
experts have no gate (h = relu(up x)^2). Attention is grouped-query (64 query heads, 8 key heads of 128) with query and
key norms; three layers in four attend to a window of 512 positions with rotary positions, the fourth to every
position with none. Every block has sandwich norms and learned residual scales; the router is a sigmoid whose bias
picks the experts but not their weights, and each expert's output is RMS-normed and scaled by its own norm row. What
it supports next to the others: [models](index.md).

## Status

The pack converter, the CPU experts, the chat dialect and the registry entry are in the tree; the GPU forward pass is
not yet, so a pack does not run. The Compact release (IQ2_XXS experts, Q2_K down on the edge layers) is 193 GiB: it
needs the RAM of two machines ([two nodes](../architecture/two-node.md)).

## Pack

```sh
python3 tools/convert/convert.py --gguf Ergo-1.0-Compact-00001-of-00010.gguf --out Ergo-1.0-Compact.basalt
```

The sections: [Ergo pack](../model-file/ergo.md).
