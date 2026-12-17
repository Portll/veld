"""NV-Embed-v2 behind an OpenAI-compatible /v1/embeddings for veld.

llama.cpp cannot serve NV-Embed-v2 (bidirectional Mistral + latent-attention pooling), so this runs
the model's own remote code under transformers. Configured by ~/.config/veld/nvembed.env through
nvembed-server.sh:

  NVEMBED_MODEL       HF id, local path, or an FP8 checkpoint directory (default nvidia/NV-Embed-v2)
  NVEMBED_ALIAS       the id /v1/models lists; must equal VELD_EMBEDDING_API_MODEL
  NVEMBED_PORT        default 8096
  NVEMBED_MAX_TOKENS  per input, instruction included (default 2048)
  NVEMBED_BATCH       inputs per forward pass (default 8)
  NVEMBED_API_KEY     when set, every request needs it as a Bearer token
  NVEMBED_WEIGHTS     fp16 (default) or fp8: the decoder's linear weights held as float8_e4m3fn
                      with a per-output-channel scale, halving resident memory. An FP8
                      checkpoint directory is always fp8.
  NVEMBED_IDLE_UNLOAD_SECS
                      free the weights after this long without an embedding request; the next one
                      waits for a reload. 0 (default) never unloads. /health, /v1/models and
                      /tokenize neither count as use nor cause a reload; /health says "loaded".

  nvembed-server.py --convert-fp8 DIR
      writes NVEMBED_MODEL as a self-contained FP8 checkpoint (~8 GB, against ~15 GB fp16) into
      DIR, one shard at a time. Shards fetched from the hub cache are deleted once converted, so
      the disk never holds the whole fp16 model. Needs HF_HUB_OFFLINE=0 when shards must download.

An input that starts with "Instruct: ...\\nQuery: " has that prefix passed to encode() as the
instruction, which NV-Embed masks out of pooling; sending it inline would pool over it.
"""

import gc
import glob
import json
import os
import queue
import re
import shutil
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import chain

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers import AutoModel, PreTrainedModel
from transformers.dynamic_module_utils import get_class_from_dynamic_module
from transformers.modeling_outputs import BaseModelOutputWithPast

MODEL = os.environ.get("NVEMBED_MODEL", "nvidia/NV-Embed-v2")
FP8_SHARD_GLOB = "model-fp8-*.safetensors"
FP8_CHECKPOINT = os.path.isdir(MODEL) and bool(glob.glob(os.path.join(MODEL, FP8_SHARD_GLOB)))
DECODER_LINEAR = re.compile(r"^embedding_model\.layers\.\d+\.(self_attn|mlp)\.\w+_proj\.weight$")
ALIAS = os.environ.get("NVEMBED_ALIAS", "nv-embed-v2")
PORT = int(os.environ.get("NVEMBED_PORT", "8096"))
MAX_TOKENS = int(os.environ.get("NVEMBED_MAX_TOKENS", "2048"))
BATCH = int(os.environ.get("NVEMBED_BATCH", "8"))
API_KEY = os.environ.get("NVEMBED_API_KEY") or None
WEIGHTS = os.environ.get("NVEMBED_WEIGHTS", "fp16")
if WEIGHTS not in ("fp16", "fp8"):
    sys.exit(f"nvembed: NVEMBED_WEIGHTS must be fp16 or fp8, not {WEIGHTS!r}")
if FP8_CHECKPOINT:
    WEIGHTS = "fp8"
FP8_MAX = torch.finfo(torch.float8_e4m3fn).max
QUERY_MARK = "\nQuery: "
# How long the worker waits for more requests to fill a batch once one has arrived.
GATHER_SECONDS = 0.01


def idle_unload_seconds(raw):
    try:
        seconds = float(raw or 0)
    except ValueError:
        seconds = -1.0
    if not 0 <= seconds < float("inf"):
        sys.exit(f"nvembed: NVEMBED_IDLE_UNLOAD_SECS must be a number of seconds, 0 for never, not {raw!r}")
    return seconds


IDLE_UNLOAD = idle_unload_seconds(os.environ.get("NVEMBED_IDLE_UNLOAD_SECS"))


def log(text):
    # The log is on a disk that has filled up; a failed write must not end the worker thread.
    try:
        print(f"nvembed: {text}", flush=True)
    except OSError:
        pass


def bidirectional_forward(self, input_ids=None, attention_mask=None, **_):
    h = self.embed_tokens(input_ids)
    pos = torch.arange(h.shape[1], device=h.device).unsqueeze(0)
    rope = self.rotary_emb(h, pos)
    keep = attention_mask[:, None, None, :].to(h.dtype)
    mask = ((1.0 - keep) * torch.finfo(h.dtype).min).expand(-1, 1, h.shape[1], -1)
    for layer in self.layers:
        out = layer(h, attention_mask=mask, position_ids=pos, position_embeddings=rope)
        h = out[0] if isinstance(out, tuple) else out
    return BaseModelOutputWithPast(last_hidden_state=self.norm(h))


def fp8_quantize(weight):
    w = weight.to(torch.float16).float()
    scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / FP8_MAX
    return (w / scale).to(torch.float8_e4m3fn), scale.to(torch.float16)


class Fp8Linear(torch.nn.Module):
    # MPS stores float8_e4m3fn but has no FP8 matmul, so each call upcasts this one weight to fp16.
    def __init__(self, linear):
        super().__init__()
        weight_fp8, scale = fp8_quantize(linear.weight.data)
        self.register_buffer("weight_fp8", weight_fp8)
        self.register_buffer("scale", scale)
        self.bias = linear.bias

    def forward(self, x):
        return F.linear(x, self.weight_fp8.to(x.dtype) * self.scale, self.bias)


def quantize_fp8(model):
    for layer in model.embedding_model.layers:
        for block in (layer.self_attn, layer.mlp):
            for name, child in list(block.named_children()):
                if isinstance(child, torch.nn.Linear):
                    setattr(block, name, Fp8Linear(child))


def load_fp8_checkpoint():
    # Not AutoConfig: from a local directory it imports configuration_nvembed under another module
    # path than modeling_nvembed does, and the sub-configs then miss the classes AutoModel registered.
    model_class = get_class_from_dynamic_module("modeling_nvembed.NVEmbedModel", MODEL)
    config = model_class.config_class.from_pretrained(MODEL)
    with torch.device("meta"):
        model = model_class(config).half()
    quantize_fp8(model)
    weights = {}
    for shard in sorted(glob.glob(os.path.join(MODEL, FP8_SHARD_GLOB))):
        weights.update(load_file(shard))
    model.load_state_dict(weights, strict=True, assign=True)
    del weights
    inner = model.embedding_model
    # inv_freq is a non-persistent buffer: absent from the checkpoint, left empty by the meta build.
    inner.rotary_emb = type(inner.rotary_emb)(config=inner.config).half()
    empty = [n for n, t in chain(model.named_parameters(), model.named_buffers()) if t.is_meta]
    if empty:
        raise RuntimeError(f"nvembed: {len(empty)} tensors not in the FP8 checkpoint, e.g. {empty[0]}")
    return model


def load_model():
    # The remote code targets transformers 4.42: its __init__ never calls post_init (which sets
    # this in 5.x) and its bidirectional forward uses the removed legacy-cache and 4D-mask helpers.
    if not hasattr(PreTrainedModel, "all_tied_weights_keys"):
        PreTrainedModel.all_tied_weights_keys = {}
    device = "mps" if torch.backends.mps.is_available() else (
        "cuda" if torch.cuda.is_available() else "cpu")
    if FP8_CHECKPOINT:
        model = load_fp8_checkpoint()
    else:
        # .half(): the latent-attention block otherwise stays fp32 and sdpa rejects mixed dtypes.
        model = AutoModel.from_pretrained(
            MODEL, trust_remote_code=True, torch_dtype=torch.float16
        ).half()
        # After .half(), which would cast float8 buffers back to fp16; before .to(device), so the
        # fp16 copy of each weight is freed on the CPU and never reaches the GPU heap.
        if WEIGHTS == "fp8":
            quantize_fp8(model)
    model = model.to(device).eval()
    type(model.embedding_model).forward = bidirectional_forward
    for layer in model.embedding_model.layers:
        layer.self_attn.is_causal = False
    return model, device


def split_instruction(text):
    if text.startswith("Instruct: ") and QUERY_MARK in text:
        cut = text.index(QUERY_MARK) + len(QUERY_MARK)
        return text[:cut], text[cut:]
    return "", text


class Job:
    def __init__(self, texts):
        self.parts = [split_instruction(t) for t in texts]
        self.vectors = [None] * len(texts)
        self.prompt_tokens = 0
        self.error = None
        self.done = threading.Event()


class Encoder:
    # After __init__ only the worker thread touches the model, so a load, a batch and an unload never
    # overlap: a request that arrives during an unload waits in the queue and is served by the reload.
    def __init__(self, idle_unload=0.0):
        self.model, self.device = load_model()
        # Kept through an unload: handler threads count tokens with it.
        self.tokenizer = self.model.tokenizer
        self.idle_unload = idle_unload
        self.jobs = queue.Queue()
        threading.Thread(target=self.run, daemon=True).start()

    def count(self, text):
        return len(self.tokenizer(text, add_special_tokens=True)["input_ids"])

    def embed(self, texts):
        job = Job(texts)
        self.jobs.put(job)
        job.done.wait()
        if job.error:
            raise job.error
        return job

    @property
    def loaded(self):
        return self.model is not None

    def unload(self):
        self.model = None
        gc.collect()
        if self.device == "mps":
            torch.mps.empty_cache()
        log(f"idle for {self.idle_unload:g}s, weights unloaded")

    def reload(self):
        started = time.monotonic()
        self.model, self.device = load_model()
        log(f"weights reloaded in {time.monotonic() - started:.1f}s")

    def next_job(self):
        if not (self.idle_unload and self.loaded):
            return self.jobs.get()
        try:
            return self.jobs.get(timeout=self.idle_unload)
        except queue.Empty:
            self.unload()
            return self.jobs.get()

    def run(self):
        while True:
            pending = [self.next_job()]
            deadline = time.monotonic() + GATHER_SECONDS
            while (left := deadline - time.monotonic()) > 0:
                try:
                    pending.append(self.jobs.get(timeout=left))
                except queue.Empty:
                    break
            try:
                if not self.loaded:
                    self.reload()
                self.encode_jobs(pending)
            except Exception as e:  # one bad batch or failed reload must not kill the worker
                for job in pending:
                    job.error = e
            for job in pending:
                job.done.set()

    def encode_jobs(self, jobs):
        by_instruction = {}
        for job in jobs:
            for i, (instruction, body) in enumerate(job.parts):
                by_instruction.setdefault(instruction, []).append((job, i, body))
        for instruction, items in by_instruction.items():
            # Similar lengths per batch keep right-padding, and so wasted compute, small.
            items.sort(key=lambda item: len(item[2]))
            for start in range(0, len(items), BATCH):
                chunk = items[start:start + BATCH]
                with torch.no_grad():
                    vectors = self.model.encode(
                        [body for _, _, body in chunk],
                        instruction=instruction,
                        max_length=MAX_TOKENS,
                    )
                    vectors = F.normalize(vectors.float(), p=2, dim=1).cpu().tolist()
                # Every batch pads to its own length, so the MPS allocator caches a block per
                # shape and never returns them: the process grew past RAM into swap and got killed.
                if self.device == "mps":
                    torch.mps.empty_cache()
                for (job, i, body), vector in zip(chunk, vectors):
                    job.vectors[i] = vector
                    job.prompt_tokens += min(self.count(instruction + body), MAX_TOKENS)


ENCODER = None


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def reply(self, status, body=None):
        data = b"" if body is None else json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if data and self.command != "HEAD":
            self.wfile.write(data)

    def authorised(self):
        if API_KEY and self.headers.get("Authorization") != f"Bearer {API_KEY}":
            self.reply(401, {"error": {"message": "invalid api key"}})
            return False
        return True

    def read_json(self):
        length = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(length) or b"{}")

    def do_HEAD(self):
        self.reply(200)

    def do_GET(self):
        if not self.authorised():
            return
        if self.path.rstrip("/") in ("/v1/models", "/models"):
            self.reply(200, {"object": "list", "data": [
                {"id": ALIAS, "object": "model", "owned_by": "local",
                 "max_input_tokens": MAX_TOKENS}]})
        elif self.path.rstrip("/") in ("", "/health"):
            self.reply(200, {"status": "ok", "model": ALIAS, "loaded": ENCODER.loaded})
        else:
            self.reply(404, {"error": {"message": f"no route {self.path}"}})

    def do_POST(self):
        if not self.authorised():
            return
        try:
            req = self.read_json()
        except ValueError as e:
            return self.reply(400, {"error": {"message": f"bad json: {e}"}})
        path = self.path.rstrip("/")
        if path == "/tokenize":
            return self.reply(200, {"tokens": [0] * ENCODER.count(str(req.get("content", "")))})
        if path not in ("/v1/embeddings", "/embeddings"):
            return self.reply(404, {"error": {"message": f"no route {self.path}"}})
        model = req.get("model")
        if model not in (None, ALIAS):
            return self.reply(404, {"error": {"message": f"model {model!r} is not served here; {ALIAS!r} is"}})
        texts = req.get("input")
        if isinstance(texts, str):
            texts = [texts]
        if not isinstance(texts, list) or not texts or not all(isinstance(t, str) for t in texts):
            return self.reply(400, {"error": {"message": "input must be a string or a list of strings"}})
        try:
            job = ENCODER.embed(texts)
        except Exception as e:
            return self.reply(500, {"error": {"message": f"{type(e).__name__}: {e}"}})
        self.reply(200, {
            "object": "list",
            "model": ALIAS,
            "data": [{"object": "embedding", "index": i, "embedding": v}
                     for i, v in enumerate(job.vectors)],
            "usage": {"prompt_tokens": job.prompt_tokens, "total_tokens": job.prompt_tokens},
        })


def convert_fp8(out_dir):
    from huggingface_hub import hf_hub_download, snapshot_download

    out_dir = os.path.abspath(os.path.expanduser(out_dir))
    local = os.path.isdir(MODEL)
    source = MODEL if local else snapshot_download(MODEL, ignore_patterns=["*.safetensors"])
    partial = out_dir + ".partial"
    shutil.rmtree(partial, ignore_errors=True)
    os.makedirs(os.path.dirname(out_dir), exist_ok=True)
    shutil.copytree(source, partial, ignore=shutil.ignore_patterns(
        "*.safetensors", "model.safetensors.index.json", ".gitattributes", "*.md", "images"))

    # The remote code loads its tokenizer from text_config._name_or_path, a hub id by default; the
    # checkpoint must not depend on a hub cache that disk cleanups treat as re-downloadable.
    config_path = os.path.join(partial, "config.json")
    with open(config_path) as f:
        config = json.load(f)
    config["_name_or_path"] = out_dir
    if config.get("text_config"):
        config["text_config"]["_name_or_path"] = out_dir
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)

    with open(os.path.join(source, "model.safetensors.index.json")) as f:
        shards = sorted(set(json.load(f)["weight_map"].values()))
    for n, shard in enumerate(shards, 1):
        path = os.path.join(MODEL, shard) if local else hf_hub_download(MODEL, shard)
        converted = {}
        with safe_open(path, framework="pt") as f:
            for key in f.keys():
                tensor = f.get_tensor(key)
                if DECODER_LINEAR.match(key):
                    stem = key[: -len("weight")]
                    converted[stem + "weight_fp8"], converted[stem + "scale"] = fp8_quantize(tensor)
                else:
                    converted[key] = tensor.to(torch.float16) if tensor.is_floating_point() else tensor
        save_file(converted, os.path.join(partial, f"model-fp8-{n:05d}-of-{len(shards):05d}.safetensors"))
        del converted
        if not local:
            os.remove(os.path.realpath(path))
            os.remove(path)
        print(f"nvembed: converted {shard} ({n}/{len(shards)})", flush=True)

    if os.path.exists(out_dir):
        retired = out_dir + ".old"
        shutil.rmtree(retired, ignore_errors=True)
        os.rename(out_dir, retired)
        os.rename(partial, out_dir)
        shutil.rmtree(retired)
    else:
        os.rename(partial, out_dir)
    print(f"nvembed: FP8 checkpoint written to {out_dir}", flush=True)


def main():
    global ENCODER
    if len(sys.argv) == 3 and sys.argv[1] == "--convert-fp8":
        return convert_fp8(sys.argv[2])
    if len(sys.argv) > 1:
        sys.exit("usage: nvembed-server.py [--convert-fp8 DIR]")
    started = time.monotonic()
    ENCODER = Encoder(IDLE_UNLOAD)
    print(f"nvembed: {MODEL} as {ALIAS!r} on {ENCODER.device} ({WEIGHTS}), loaded in "
          f"{time.monotonic() - started:.0f}s; listening on 127.0.0.1:{PORT}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()


if __name__ == "__main__":
    sys.exit(main())
