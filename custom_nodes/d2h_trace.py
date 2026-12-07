import os, collections, traceback
if os.environ.get("PROF_D2H") == "1":
    import torch, comfy.samplers as S
    cnt = collections.Counter()
    def site():
        for fr in reversed(traceback.extract_stack()[:-2]):
            if "site-packages/torch" not in fr.filename:
                return f"{fr.filename.split('/')[-2]}/{fr.filename.split('/')[-1]}:{fr.lineno} {fr.name}"
        return "?"
    def wrap(cls, name):
        o = getattr(cls, name)
        def f(self, *a, **k):
            if self.device.type == "xpu": cnt[(name, site())] += 1
            return o(self, *a, **k)
        setattr(cls, name, f)
    for n in ("item", "cpu", "tolist", "numpy", "__bool__", "__float__", "__int__"): wrap(torch.Tensor, n)
    o_to = torch.Tensor.to
    def to(self, *a, **k):
        d = k.get("device", a[0] if a and isinstance(a[0], (str, torch.device)) else None)
        if self.device.type == "xpu" and d is not None and torch.device(d).type == "cpu": cnt[("to_cpu", site())] += 1
        return o_to(self, *a, **k)
    torch.Tensor.to = to
    orig = S.CFGGuider.sample; st = {"n": 0}
    def sample(self, *a, **k):
        st["n"] += 1; cnt.clear()
        r = orig(self, *a, **k)
        open(os.path.join(os.environ.get("XEPI_ROOT", "/data/xepiflow"), "d2h.txt"), "w").write("\n".join(f"{v:6d} {k}" for k, v in cnt.most_common(25)))
        return r
    S.CFGGuider.sample = sample
NODE_CLASS_MAPPINGS = {}
