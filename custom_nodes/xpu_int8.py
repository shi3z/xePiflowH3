import os
if os.environ.get("XPU_INT8", "0") == "1":
    import torch, comfy.model_management as mm
    _orig = mm.supports_int8_compute
    def supports_int8_compute(device=None):
        if mm.is_intel_xpu() and not mm.is_device_cpu(device):
            return True
        return _orig(device)
    mm.supports_int8_compute = supports_int8_compute

    if os.environ.get("XPU_INT8_FUSED", "1") == "1":
        import comfy_kitchen.backends.eager as eb
        import comfy_kitchen.backends.eager.quantization as eq
        import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from int8fast import int8_linear_fast
        _orig_lin = eb.int8_linear
        def int8_linear(x, weight, weight_scale, bias=None, out_dtype=torch.bfloat16, convrot=False,
                        convrot_groupsize=256, input_act=None, input_act_weight=None, input_act_eps=0.0,
                        residual=None, residual_scale=None):
            if x.device.type != "xpu" or x.shape[-1] % 256 != 0 or (convrot and x.shape[-1] % convrot_groupsize):
                return _orig_lin(x, weight, weight_scale, bias, out_dtype, convrot, convrot_groupsize,
                                 input_act, input_act_weight, input_act_eps, residual, residual_scale)
            x = eq._apply_input_act(x, input_act, input_act_weight, input_act_eps)
            out = int8_linear_fast(x, weight, weight_scale, bias, out_dtype, convrot, convrot_groupsize)
            return eq._apply_residual(out, residual, residual_scale)
        eb.int8_linear = int8_linear
NODE_CLASS_MAPPINGS = {}
