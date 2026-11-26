// How split decode attention cuts the keys: attn_split.comp and attn_merge.comp must agree.
// Keys are positions lo..pos (the last `win` for SWA layers), n of them, in ranges of len: at least kSplitMin, and
// whole 64-key chunks, as attn_split.comp walks them.
const uint kSplitMin = 64u;

void split_keys(uint pos, uint win, uint splits, out uint lo, out uint n, out uint len) {
    lo = (win != 0u && pos + 1u > win) ? pos + 1u - win : 0u;
    n = pos - lo + 1u;
    len = (max(kSplitMin, (n + splits - 1u) / splits) + 63u) & ~63u;
}
