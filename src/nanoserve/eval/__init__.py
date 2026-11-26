"""quality eval harness for quantized engine variants.

each quant mode gets a perplexity number on a fixed natural-text slice and
an accuracy number on a multiple-choice completion task. the aim is not to
reproduce published leaderboards but to compare quantization modes, with
fp16 as the reference. nothing enforces a pass threshold.
"""
