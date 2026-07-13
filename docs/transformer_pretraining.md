# Transformer Pretraining

The self-supervised training module adapts LLM-style pretraining ideas to neural time-series.

## Masked time-series modeling

Random patch spans are replaced by a learned mask token. The reconstruction head predicts the raw flattened signal patch. Loss is computed only over masked positions.

## Contrastive representation learning

Two augmented views of each neural window are generated with noise, temporal masking, channel dropout, and amplitude scaling. A projection head maps CLS embeddings into a contrastive space and optimizes NT-Xent.

## Next-window prediction

Patch token `i` predicts raw patch `i + 1` under a strict upper-triangular
attention mask, giving a causal sequence objective analogous to next-token
prediction. A regression test verifies that changing a future target patch
cannot change the prediction made from its preceding context.

Results generated before the causal mask was introduced are invalid for
forecasting claims because the bidirectional encoder could attend to the target
patch. They are retained only as historical artifacts and are not headline
evidence.

## Fine-tuning

Pretrained weights are loaded with `strict=False`, allowing the classification head to adapt while reusing encoder representations. This mirrors the pretrain -> fine-tune recipe used in modern language and representation learning systems.
