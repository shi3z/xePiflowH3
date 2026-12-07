import os, sys, json
if os.environ.get("SPARSE_ATTN", "0") == "1":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import logging, comfy.ops
    from sparse_attn import sparse_sdpa
    import comfy.ldm.minimax.model as mm
    CFG = os.path.join(os.environ.get("XEPI_ROOT", "/data/xepiflow"), "sparse.cfg")   # json, re-read on change: {"B":1024,"kk":3,"dense_blocks":[0,1],"sparse_steps":[0,1],"nblk":50,"nsteps":2,"off":false}
    st = {"mtime": 0, "cfg": {}, "blk": -1, "calls": 0}
    def cfg():
        try:
            m = os.path.getmtime(CFG)
            if m != st["mtime"]:
                st["cfg"] = json.load(open(CFG)); st["mtime"] = m; logging.info(f"sparse_xpu cfg: {st['cfg']}")
        except FileNotFoundError:
            st["cfg"] = {"off": True}
        return st["cfg"]
    _orig_fwd = mm.Attention.forward
    def fwd(self, x, rope_freqs=None, transformer_options={}):
        st["blk"] = transformer_options.get("block_index", -1)
        return _orig_fwd(self, x, rope_freqs=rope_freqs, transformer_options=transformer_options)
    mm.Attention.forward = fwd
    _orig_sdpa = comfy.ops.scaled_dot_product_attention
    def sdpa(q, k, v, *a, **kw):
        if (q.device.type == "xpu" and q.dim() == 4 and q.shape[0] == 1 and q.shape[-2] >= 12288
                and q.shape == k.shape == v.shape and kw.get("attn_mask") is None and not a):
            c = cfg(); n = st["calls"]; st["calls"] += 1
            step = (n // c.get("nblk", 50)) % c.get("nsteps", 2)
            if (not c.get("off") and st["blk"] not in c.get("dense_blocks", [0, 1]) and step in c.get("sparse_steps", [0, 1])):
                return sparse_sdpa(q, k, v, c.get("B", 1024), c.get("kk", 3), dense_sdpa=_orig_sdpa, pooled=c.get("pooled", False))
        return _orig_sdpa(q, k, v, *a, **kw)
    comfy.ops.scaled_dot_product_attention = sdpa
    logging.info("sparse_xpu installed (cfg file driven)")
NODE_CLASS_MAPPINGS = {}
