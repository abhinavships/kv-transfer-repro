"""Transfer + selective recompute: the target re-reads only the tokens the map handles worst, in place, on top of the mapped cache.

Token score = "rank disagreement" (RaReCache, arXiv 2610.11358): energy of the mapped key/value outside the map's top-r output directions.
With data-aware SVD factors (compress_local.py) those directions are already the first r columns, so the score is nearly free.
"""
import torch
import kv14b as b
from transformers import DynamicCache

def score_from_outputs(y, mu, V):                       # y [T, F] mapped output, V [F, r] top directions of calibration outputs
    z = y - mu; return z.square().sum(1) - (z @ V).square().sum(1)
def pick(score, n, always=()):
    """Sorted positions: the n best-scoring tokens after position 0 (always native already) plus any forced ones."""
    s = score.float().clone(); s[0] = float("-inf")
    if len(always): s[torch.as_tensor(always, device=s.device)] = float("inf")
    return s.topk(min(max(n, len(always)), len(s) - 1)).indices.sort().values

class _Patch(DynamicCache):
    """Writes the recomputed rows into an existing full-length cache and returns the whole thing to attention."""
    def __init__(self, full, pos): super().__init__(); self.full, self.pos = full, pos
    def update(self, k, v, l, *a, **kw):
        K, V = b.kvs(self.full, l); K[:, :, self.pos], V[:, :, self.pos] = k.to(K.dtype), v.to(V.dtype); return K, V
    def get_seq_length(self, *a, **kw): return 0

def recompute(model, cache, toks, pos):
    """In place. Each chosen token attends to everything before it: mapped entries, or recomputed ones where they exist."""
    if len(pos) == 0: return cache
    T = b.kvs(cache, 0)[0].shape[2]; assert T == len(toks)
    mask = (torch.arange(T, device=pos.device)[None] <= pos[:, None])[None, None]
    model.model(input_ids=torch.as_tensor(toks, device=pos.device)[pos][None], position_ids=pos[None], attention_mask={"full_attention": mask}, past_key_values=_Patch(cache, pos), use_cache=True)
    return cache
