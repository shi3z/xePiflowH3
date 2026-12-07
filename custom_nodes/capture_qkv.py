"""Capture real self-attention q/k/v of the pi-H3 DiT for offline sparse-attention studies.
CAPTURE_QKV=1 on server start. Saves bf16 [1,H,L,D] tensors for chosen (step, block) pairs under $XEPI_ROOT/qkv/ plus layout meta.json.
Env: CAPTURE_BLOCKS="2,10,25,40,48" CAPTURE_STEPS="0,1"  (a run = 2 forward passes of 50 blocks)."""
import os, sys, json
if os.environ.get("CAPTURE_QKV", "0") == "1":
    import logging, torch, comfy.ops
    import comfy.ldm.minimax.model as mm
    ROOT = os.environ.get("XEPI_ROOT", "/data/xepiflow"); OUT = os.path.join(ROOT, "qkv"); os.makedirs(OUT, exist_ok=True)
    BLOCKS = {int(x) for x in os.environ.get("CAPTURE_BLOCKS", "2,10,25,40,48").split(",")}
    STEPS = {int(x) for x in os.environ.get("CAPTURE_STEPS", "0,1").split(",")}
    NBLK = int(os.environ.get("CAPTURE_NBLK", 50))
    st = {"blk": -1, "calls": 0, "meta": False, "done": set()}
    _fwd = mm.Attention.forward
    def fwd(self, x, rope_freqs=None, transformer_options={}):
        st["blk"] = transformer_options.get("block_index", -1)
        lay = transformer_options.get("minimax_h3_layout")
        if lay is not None and not st["meta"]:
            json.dump({"segments": [list(map(lambda v: v if isinstance(v, (int, str)) else str(v), s)) for s in lay.segments],
                       "signature": [int(v) for v in lay.signature], "seq_len": int(lay.seq_len)}, open(os.path.join(OUT, "meta.json"), "w"))
            st["meta"] = True
        return _fwd(self, x, rope_freqs=rope_freqs, transformer_options=transformer_options)
    mm.Attention.forward = fwd
    _sdpa = comfy.ops.scaled_dot_product_attention
    def sdpa(q, k, v, *a, **kw):
        if q.device.type == "xpu" and q.dim() == 4 and q.shape[0] == 1 and q.shape[-2] >= 12288 and q.shape == k.shape == v.shape:
            n = st["calls"]; st["calls"] += 1; step = n // NBLK
            key = (step, st["blk"])
            if step in STEPS and st["blk"] in BLOCKS and key not in st["done"]:
                st["done"].add(key)
                torch.save({"q": q.cpu(), "k": k.cpu(), "v": v.cpu(), "step": step, "blk": st["blk"]}, os.path.join(OUT, f"s{step}_b{st['blk']}.pt"))
                logging.info(f"capture_qkv: saved step={step} block={st['blk']} shape={tuple(q.shape)}")
        return _sdpa(q, k, v, *a, **kw)
    comfy.ops.scaled_dot_product_attention = sdpa
    logging.info("capture_qkv installed")
NODE_CLASS_MAPPINGS = {}
