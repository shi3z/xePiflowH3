#!/usr/bin/env python3
"""pi-H3 2-step DWD T2V via ComfyUI API. usage: run_pih3.py NAME W H FRAMES [SEED] [PROMPT_TAG]"""
import json, sys, time, urllib.request, os
URL = os.environ.get("COMFY", "http://127.0.0.1:8189")
name, W, H, L = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
seed = int(sys.argv[5]) if len(sys.argv) > 5 else 42
steps = int(os.environ.get("STEPS", 2))
attn = os.environ.get("SPARSE", "0") == "1"
prompt = os.environ.get("H3_PROMPT", """integrated_multimodal_description: [Shot 1] Live-action, cinematic, a slow push-in through a dim server room overgrown with cobwebs, a single old computer monitor glowing at the center showing a progress bar stuck at "99%", dust drifting through a shaft of cold light.

overall_soundscape: A low electrical hum and the slow creak of an office chair.

non_diegetic_music: Ominous low brass builds slowly.""")
g = {
 "1": {"class_type": "UNETLoader", "inputs": {"unet_name": os.environ.get("UNET", "minimax_h3_fl2va_pruned_int8_convrot.safetensors"), "weight_dtype": "default"}},
 "2": {"class_type": "Load LakonLab Adapter", "inputs": {"model": ["1", 0], "adapter_name": f"pi_h3_1_5_{steps}step_dwd_adapter_int8_convrot.safetensors", "adapter_strength": 1.0}},
 "3": {"class_type": "CLIPLoader", "inputs": {"clip_name": os.environ.get("CLIP", "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"), "type": "minimax", "device": "default"}},
 "4": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_video_vae_int8_convrot.safetensors"}},
 "5": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_audio_vae_fp32.safetensors"}},
 "6": {"class_type": "MiniMaxH3ImageToVideo", "inputs": {"clip": ["3", 0], "vae": ["4", 0], "prompt": prompt, "width": W, "height": H, "length": L}},
 "7": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
 "19": {"class_type": "MiniMaxH3SigmaShift", "inputs": {"model": ["2", 0], "shift_video": 12.0 + (int(os.environ.get("SALT", 0)) % 1000) * 1e-7, "shift_audio": 3.0}},
 "8": {"class_type": "pi-Flow Scheduler", "inputs": {"model": ["19", 0], "steps": steps, "min_raw_t": 0.0, "max_raw_t": 1.0, "final_step_size_scale": 0.5}},
 "9": {"class_type": "BasicGuider", "inputs": {"model": ["19", 0], "conditioning": ["6", 0]}},
 "10": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
 "11": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["10", 0], "guider": ["9", 0], "sampler": ["7", 0], "sigmas": ["8", 0], "latent_image": ["6", 1]}},
 "12": {"class_type": "DWD Decode", "inputs": {"samples": ["11", 0]}},
 "13": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["11", 0], "vae": ["5", 0]}},
 "14": {"class_type": "CreateVideo", "inputs": {"images": ["12", 0], "audio": ["13", 0], "fps": 24}},
 "15": {"class_type": "SaveVideo", "inputs": {"video": ["14", 0], "filename_prefix": f"pih3/{name}", "format": "auto", "codec": "auto"}},
}
if attn:
    g["20"] = {"class_type": "BlockSparseAttention", "inputs": {"model": ["19", 0], "selection": "sol-attn", "selection.tau": 1.0, "start_percent": 0.0, "end_percent": 1.0, "dense_blocks": "0, 1", "min_tokens": 12288, "extra_tokens": 0, "sink_conditioning": "exact_kv_and_rows", "verbose": True}}
    g["8"]["inputs"]["model"] = ["20", 0]; g["9"]["inputs"]["model"] = ["20", 0]
def post(p, d=None):
    r = urllib.request.Request(URL + p, data=json.dumps(d).encode() if d else None, headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r))
t0 = time.time()
pid = post("/prompt", {"prompt": g})["prompt_id"]
while True:
    h = post("/history/" + pid) if False else json.load(urllib.request.urlopen(URL + "/history/" + pid))
    if pid in h: break
    time.sleep(1)
h = h[pid]; wall = time.time() - t0
print(json.dumps({"name": name, "W": W, "H": H, "L": L, "steps": steps, "wall": round(wall, 1), "status": h["status"]["status_str"]}))
if h["status"]["status_str"] != "success": print(json.dumps(h["status"]["messages"][-3:], indent=1)[:3000])
