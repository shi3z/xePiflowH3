import os
if os.environ.get("PROF") == "1":
    import torch, comfy.samplers as S
    orig = S.CFGGuider.sample
    state = {"n": 0}
    def sample(self, *a, **k):
        state["n"] += 1
        if state["n"] != int(os.environ.get("PROF_RUN", 2)):
            return orig(self, *a, **k)
        from torch.profiler import profile, ProfilerActivity
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.XPU]) as p:
            r = orig(self, *a, **k); torch.xpu.synchronize()
        open(os.path.join(os.environ.get("XEPI_ROOT", "/data/xepiflow"), "prof.txt"), "w").write(p.key_averages().table(sort_by="self_xpu_time_total", row_limit=40, max_name_column_width=80))
        return r
    S.CFGGuider.sample = sample
NODE_CLASS_MAPPINGS = {}
