# Model card: K128, a network trained further on made ink

**It is no better reader.** At two places of PHerc 0211 where others have published writing or an ink map, the lines stood out from the gaps between them by 1.02 before this training and by .96 after: a change of -.05, 95 % range [-.30, +.20].

**It calls bare papyrus ink far more often.** Its middle answer on untouched papyrus rose from .198 to .374. The share of untouched pixels over one half rose from .066 to .335.

So don't use it to look for writing. Don't take over a threshold from the network it comes from. It is here so that others can look at what made ink does to a strong network.

| | |
|---|---|
| Starts from | `studio-softloss-20261023` by Priyank Aranke, [vesuvius-studio-multiscroll-cpt](https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt), sha256 `96b326286e38de99047f7cab36170c53749a18d5f43e5fde0c7c20f2980b0e90` |
| Changed | trained further for 1,120 steps of 16 windows; same shape, same input |
| File | `K128_001120.safetensors`, 0.9 GB, sha256 `6b84a7624a339b37ecd0fa9d9df69cdb3f9999d1b11f8c7ab60fa5b6bb542cea`; not in this folder: it lies on the [release page](https://github.com/kamenlevi/synthetic-ink/releases) |
| Licence | CC BY-NC 4.0, like the network it comes from |

**Food.** 40 %: 7,168 windows of PHerc 0826, 0358 and 0813, each with one made stroke and one twin without ink. Half of the strokes were a thin film like the one in `mixed-ink/`, on a slightly loosened surface. The other half were built from columns measured under real ink. 60 %: labelled windows of PHerc 0139, 0841 and 0009B with real ink. Pixels that nobody touched carried no label, and that is probably why the network grew loud there.

**What it learned**, over 200 windows it had not trained on (seven squares of the same three scrolls). The number says how often a pixel with made ink gets a higher answer than a pixel of a twin; .5 is guessing. All pixels are in one pile.

| made ink | before | after |
|---|---|---|
| both kinds | .605 | .765 |
| built from real ink's columns | .661 | .838 |
| thin film | .559 | .691 |

Counted window by window, only 51 of 100 windows rose.

**What it had seen before.** Neither this network nor the one it comes from trained on PHerc 0211. But the maker of the first one measured it on nine marked pieces of PHerc 0211 while training it, and it trained on many other scrolls, among them PHerc 0814, 0841, 0009B, Paris 4, 0139, 1667 and 0500P2.

**Labels** came from public sets: the [814 / 841 / 9B](https://huggingface.co/datasets/paranke/vesuvius-814-841-9b-studio-training-data) and [Expanded9](https://huggingface.co/datasets/paranke/vesuvius-expanded9-training-data) training data and the [Reader labels](https://huggingface.co/datasets/domenicor046/reader-v2-labels).
