# TODO

## 1. `chunk_object`: special token split across reads is missed
`cs336_basics/tokenizer.py`, the no-match branch in `chunk_object`.
When a 4000-byte read finds no special token, the pointer advances by the full read size.
A `<|endoftext|>` that straddles two reads (e.g. `<|endof` | `text|>`) is never found,
so the cut lands at a later special token and that chunk comes out larger than intended.
Output is still correct; only chunk sizes are affected.
Same issue existed in `tests/extract_documents.py`.

## 2. Line-by-line encoding differs from `encode` on runs of newlines
Encoding text line by line can give different tokens than `encode` on the full text.
Example: `"\n\n\n"` → `encode` gives `[b'\n\n', b'\n']`, line-by-line gives three `b'\n'`.
The current parallel `encode_iterable` cuts at special tokens, so this only matters for any
line-based fallback (e.g. a non-file iterable). The existing tests don't catch it because
`tinystories_sample.txt` has no such runs.
Add a test: `encode_iterable` vs `encode` on a small text containing `\n\n\n`.
