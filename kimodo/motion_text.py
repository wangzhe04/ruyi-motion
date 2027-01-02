"""LLM2Vec for drawing. Keep the sentences in memory and visit the weights once.

Windows can charge even a temporary mapping of a whole shard against the
commit limit. Read just the rows of the vocabulary we use, then one decoder
layer at a time. Kimodo deliberately runs each sentence without padding:
changing the batch shape can change the rounded bfloat16 results.
"""
from contextlib import suppress
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import tempfile

import torch
from torch import nn


BASE = "meta-llama/Meta-Llama-3-8B-Instruct"
MNTP = "McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp"
SUPERVISED = MNTP + "-supervised"
VERSION = 1
KEEP = 1024  # About 16 MiB for 4096 floats per sentence.
DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
NO_ROOM = "Memory ran out while the text model was read"
LAYER = 1.5                     # GiB. A layer takes .9 for a moment.


def broken(path):
    return ValueError(f"{path.name} of the text model is cut off or damaged. Install the models again.")


class Weights:
    """Index the safetensors headers without mapping the data."""

    def __init__(self, folder):
        self.index = {}
        for path in sorted(folder.glob("*.safetensors")):
            try:
                with path.open("rb") as stream:
                    size, = struct.unpack("<Q", stream.read(8))
                    if size > 100_000_000:
                        raise ValueError("Invalid safetensors header")
                    header = json.loads(stream.read(size))
                header.pop("__metadata__", None)
                for name, entry in header.items():
                    start, end = entry["data_offsets"]
                    dtype, shape = DTYPES[entry["dtype"]], entry["shape"]
                    # A download that broke off is found here, before minutes of reading.
                    if end-start != math.prod(shape)*dtype.itemsize or 8+size+end > path.stat().st_size:
                        raise ValueError(f"Invalid size for {name}")
                    self.index[name] = path, 8+size+start, dtype, shape
            except (struct.error, LookupError, TypeError, ValueError) as exc:
                raise broken(path) from exc

    def read(self, name, rows=None):
        """Read a complete weight or the requested rows of the token embedding."""
        path, offset, dtype, shape = self.index[name]
        with path.open("rb") as stream:
            if rows is None:
                stream.seek(offset)
                data = bytearray(math.prod(shape)*dtype.itemsize)
                if stream.readinto(data) != len(data):
                    raise broken(path)
            else:
                count, width = shape
                stride = width*dtype.itemsize
                shape = len(rows), width
                data = bytearray(len(rows)*stride)
                view = memoryview(data)
                for i, row in enumerate(rows):
                    if not 0 <= row < count:
                        raise IndexError("Token outside vocabulary")
                    stream.seek(offset+row*stride)
                    if stream.readinto(view[i*stride:(i+1)*stride]) != stride:
                        raise broken(path)
        return torch.frombuffer(data, dtype=dtype).reshape(shape)


class Adapter(Weights):
    def __init__(self, folder):
        super().__init__(folder)
        config = json.loads((folder/"adapter_config.json").read_text("utf8"))
        self.scale = config["lora_alpha"] / config["r"]
        self.targets = config["target_modules"]

    def matrices(self, name):
        prefix = "base_model.model." + name
        return (self.read(prefix+".lora_A.weight").float(),
                self.read(prefix+".lora_B.weight").float())


class SupervisedLinear(nn.Module):
    """PEFT applies the second adapter in float32 alongside the merged layer."""

    def __init__(self, linear, a, b, scale):
        super().__init__()
        self.linear = linear
        self.register_buffer("a", a)
        self.register_buffer("b", b)
        self.scale = scale

    def forward(self, x):
        result = self.linear(x)
        change = nn.functional.linear(nn.functional.linear(x.float(), self.a), self.b)
        return (result + change*self.scale).to(result.dtype)


def _load_layer(layer, number, base, first, second):
    prefix = f"layers.{number}."
    state = {key: base.read("model."+prefix+key).bfloat16() for key in layer.state_dict()}
    layer.load_state_dict(state, assign=True)
    for name, linear in list(layer.named_modules()):
        if not isinstance(linear, nn.Linear):
            continue
        parent, target = name.rsplit(".", 1)
        if target in first.targets:
            # merge_and_unload rounds to the base dtype before the second adapter.
            a, b = first.matrices(prefix+name)
            linear.weight.add_((b @ a)*first.scale)
        if target in second.targets:
            a, b = second.matrices(prefix+name)
            setattr(layer.get_submodule(parent), target, SupervisedLinear(linear, a, b, second.scale))
    return layer.eval()


def _inputs(encoder, base, text, device):
    """The pinned Llama forward computes the mask and rotary positions once per sentence."""
    from transformers.masking_utils import create_causal_mask

    sentence = encoder._convert_to_str("", text)
    tokens = encoder.tokenize([encoder.prepare_for_tokenization(sentence)])
    ids = tokens["input_ids"][0].tolist()
    hidden = base.read("model.embed_tokens.weight", ids).unsqueeze(0).to(device, torch.bfloat16)
    positions = torch.arange(len(ids), device=device)
    mask = create_causal_mask(config=encoder.config, input_embeds=hidden,
                              attention_mask=tokens["attention_mask"].to(device),
                              cache_position=positions, past_key_values=None,
                              position_ids=positions[None])
    rotary = encoder.model.rotary_emb(hidden, position_ids=positions[None])
    return tokens, hidden, dict(attention_mask=mask, position_embeddings=rotary,
                                position_ids=positions[None], cache_position=positions)


def _left():
    """GiB that Windows still lets programs commit, or None elsewhere."""
    if os.name != "nt":
        return None
    import ctypes
    from motion_cpu_slots import _Memory
    state = _Memory(length=ctypes.sizeof(_Memory))
    return state.available/2**30 if ctypes.WinDLL("kernel32").GlobalMemoryStatusEx(ctypes.byref(state)) else None


@torch.no_grad()
def _encode(folders, texts, device, progress):
    from kimodo.model.llm2vec import LLM2Vec
    from kimodo.model.llm2vec.models.bidirectional_llama import LlamaBiModel
    from transformers import AutoConfig, AutoTokenizer

    root, mntp, supervised = folders
    base, first, second = Weights(root), Adapter(mntp), Adapter(supervised)
    config = AutoConfig.from_pretrained(root, local_files_only=True)
    config._name_or_path = BASE  # LLM2Vec selects the prompt template by name.
    config.dtype = torch.bfloat16
    config._attn_implementation = "sdpa"
    with torch.device("meta"):
        body = LlamaBiModel(config)
    body.rotary_emb = type(body.rotary_emb)(config=config, device=device)
    tokenizer = AutoTokenizer.from_pretrained(mntp, local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    encoder = LLM2Vec(body, tokenizer).eval()
    batch = [_inputs(encoder, base, text, device) for text in texts]
    for i in range(config.num_hidden_layers):
        progress(f"text encoding {i+1}/{config.num_hidden_layers}")
        # Past this point the matrix library ends the whole process instead of raising, and finished poses would go with it.
        if (left := _left()) is not None and left < LAYER:
            raise MemoryError
        layer = _load_layer(body.layers[i], i, base, first, second).to(device)
        for j, (tokens, hidden, kwargs) in enumerate(batch):
            batch[j] = tokens, layer(hidden, **kwargs), kwargs
        # Drop both references before reading the next layer.
        body.layers[i] = nn.Identity()
        del layer
    body.norm.load_state_dict({"weight": base.read("model.norm.weight").bfloat16()}, assign=True)
    body.norm.to(device)
    return [encoder.get_pooling(tokens, body.norm(hidden))[0].float().cpu()
            for tokens, hidden, _ in batch]


class FeatureStore:
    """Fixed-size float records with a checksum. A failed write just costs a later read."""

    def __init__(self, folder, models, device, width):
        self.folder = folder
        self.width = width
        self.prefix = json.dumps([VERSION, models, device, width]).encode()

    def path(self, text):
        key = hashlib.sha256(self.prefix + text.encode()).hexdigest()
        return self.folder / (key+".vec")

    def read(self, text):
        path = self.path(text)
        with suppress(OSError):
            with path.open("rb") as stream:
                digest = stream.read(32)
                raw = stream.read(4*self.width+1)
            if len(raw) == 4*self.width and digest == hashlib.sha256(raw).digest():
                return torch.frombuffer(bytearray(raw), dtype=torch.float32)

    def write(self, text, vector):
        raw = vector.numpy().tobytes()
        with suppress(OSError):
            self.folder.mkdir(parents=True, exist_ok=True)
            stream = tempfile.NamedTemporaryFile(dir=self.folder, delete=False)
            stage = Path(stream.name)
            try:
                with stream:
                    stream.write(hashlib.sha256(raw).digest())
                    stream.write(raw)
                # Each worker stages its own file on the destination volume.
                stage.replace(self.path(text))
            finally:
                stage.unlink(missing_ok=True)

    def trim(self):
        with suppress(OSError):
            files = []
            for path in self.folder.glob("*.vec"):
                with suppress(OSError):
                    files.append((path.stat().st_mtime_ns, path))
            files.sort(reverse=True)
            for _, path in files[KEEP:]:
                with suppress(OSError):
                    path.unlink()


class TextEncoder:
    """One worker's features, shared across segments, candidates and retries."""

    def __init__(self, hub, home, device="cpu", width=4096):
        self.device = device
        self.llm_dim = width
        models = []
        self.folders = []
        for name in (BASE, MNTP, SUPERVISED):
            root = hub / ("models--"+name.replace("/", "--"))
            revision = (root/"refs/main").read_text("ascii").strip()
            folder = root/"snapshots"/revision
            # Files that were put in by hand or repaired have another size or date under the same revision.
            files = [(path.name, path.stat().st_size, path.stat().st_mtime_ns) for path in sorted(folder.glob("*"))
                     if path.suffix in (".safetensors", ".json")]
            models.append((name, revision, files))
            self.folders.append(folder)
        self.store = FeatureStore(home/"embeddings/motion-text", models, device, width)
        self.features = {}

    def prepare(self, texts, progress):
        from kimodo.sanitize import sanitize_texts

        cleaned = sanitize_texts(texts)
        missing = []
        for text in dict.fromkeys(cleaned):
            if text in self.features:
                continue
            vector = self.store.read(text)
            if vector is None:
                missing.append(text)
            else:
                self.features[text] = vector
        if missing:
            try:
                vectors = _encode(self.folders, missing, self.device, progress)
            except (MemoryError, RuntimeError) as exc:
                # Python gives no words with a MemoryError, and torch those of its allocator.
                if isinstance(exc, MemoryError) or "not enough memory" in str(exc):
                    raise MemoryError(NO_ROOM+". It takes about 4 GiB beside the motion model. Close other programs and send the request again.") from exc
                raise
            for text, vector in zip(missing, vectors, strict=True):
                if vector.shape != (self.llm_dim,):
                    raise ValueError("Wrong LLM2Vec feature width")
                self.features[text] = vector
                self.store.write(text, vector)
            self.store.trim()
        return cleaned

    def __call__(self, text):
        single = isinstance(text, str)
        texts = [text] if single else text
        if any(t not in self.features for t in texts):
            texts = self.prepare(texts, lambda stage: None)
        # Kimodo zeros blank rows in place, so always hand back a fresh tensor.
        result = torch.stack([self.features[t] for t in texts])[:, None].to(self.device)
        return (result[0], 1) if single else (result, [1]*len(texts))
