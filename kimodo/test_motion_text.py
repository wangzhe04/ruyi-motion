"""Offline comparison with Kimodo's own wrapper, using only random weights."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock
import uuid

import engine

try:
    import torch
    from kimodo.model.llm2vec import LLM2VecEncoder
    from kimodo.model.llm2vec import llm2vec
    from kimodo.model.llm2vec.models.bidirectional_llama import LlamaBiModel
    from kimodo.sanitize import sanitize_texts
    from peft import LoraConfig, PeftModel
    from safetensors.torch import save_file
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import AutoConfig, AutoTokenizer, LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
except (ImportError, OSError) as exc:
    unavailable = f"Requires the motion model runtime: {exc}"
else:
    import motion_text as mt
    # Kimodo as it comes asks the network for the adapters' base model. An installation has it with the change of prepare_runtime.py, GitHub has not.
    unavailable = None if "Ruyi Windows build" in Path(llm2vec.__file__).read_text("utf8") else "Requires Kimodo as prepare_runtime.py leaves it"


WIDTH = 32


def snapshots(hub):
    folders = {}
    for name in (mt.BASE, mt.MNTP, mt.SUPERVISED):
        root = hub / ("models--"+name.replace("/", "--"))
        (root/"refs").mkdir(parents=True)
        (root/"refs/main").write_text("one", encoding="ascii")
        folders[name] = root/"snapshots/one"
        folders[name].mkdir(parents=True)
    return folders


def tiny_model(folders):
    words = "[UNK] [EOS] A person walks waves with the right hand . !".split()
    tokenizer = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]", eos_token="[EOS]",
                                  model_input_names=["input_ids", "attention_mask"])
    fast.save_pretrained(folders[mt.MNTP])
    config = LlamaConfig(vocab_size=len(words), hidden_size=WIDTH, intermediate_size=64,
                         num_attention_heads=4, num_key_value_heads=2, num_hidden_layers=2)
    config.save_pretrained(folders[mt.MNTP])
    model = LlamaForCausalLM(config).bfloat16()
    model.save_pretrained(folders[mt.BASE], max_shard_size="32KB")
    targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    for adapter, rank, alpha in ((mt.MNTP, 4, 6), (mt.SUPERVISED, 2, 7)):
        LoraConfig(r=rank, lora_alpha=alpha, target_modules=targets).save_pretrained(folders[adapter])
        weights = {}
        for name, module in model.model.named_modules():
            if name.split(".")[-1] in targets:
                prefix = "base_model.model."+name
                weights[prefix+".lora_A.weight"] = torch.randn(rank, module.in_features)*.05
                weights[prefix+".lora_B.weight"] = torch.randn(module.out_features, rank)*.05
        save_file(weights, folders[adapter]/"adapter_model.safetensors")


def reference(folders):
    # Kimodo selects both the template and the MNTP merge by exact repository
    # name. Redirect only the file lookups, keeping those decisions in Kimodo.
    config, tokenizer = AutoConfig.from_pretrained, AutoTokenizer.from_pretrained
    model, adapter = LlamaBiModel.from_pretrained, PeftModel.from_pretrained

    def local_model(name, **kwargs):
        result = model(folders[name], local_files_only=True, **kwargs)
        result.config._name_or_path = name
        return result

    with (mock.patch.object(AutoConfig, "from_pretrained", lambda name, **kw: config(folders.get(name, name), local_files_only=True)),
          mock.patch.object(AutoTokenizer, "from_pretrained", lambda name: tokenizer(folders[name], local_files_only=True)),
          mock.patch.object(LlamaBiModel, "from_pretrained", local_model),
          mock.patch.object(PeftModel, "from_pretrained", lambda body, name: adapter(body, str(folders[name]), local_files_only=True)),
          mock.patch.dict(os.environ, TEXT_ENCODER_DEVICE="cpu", TEXT_ENCODERS_DIR="")):
        return LLM2VecEncoder(mt.MNTP, mt.SUPERVISED, "bfloat16", WIDTH, device="cpu")


@unittest.skipIf(unavailable, unavailable)
class Text(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(tempfile.gettempdir()) / uuid.uuid4().hex
        cls.root.mkdir()
        cls.addClassCleanup(shutil.rmtree, cls.root)
        cls.hub = cls.root/"hub"
        cls.folders = snapshots(cls.hub)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(42)
            tiny_model(cls.folders)
            cls.reference = reference(cls.folders)

    def encoder(self):
        return mt.TextEncoder(self.hub, self.root/self.id(), width=WIDTH)

    def compare(self, texts):
        cleaned = sanitize_texts([texts] if isinstance(texts, str) else texts)
        with mock.patch.object(torch.cuda, "device_count", return_value=0):
            expected, lengths = self.reference(cleaned[0] if isinstance(texts, str) else cleaned)
        with mock.patch.object(mt, "_load_layer", wraps=mt._load_layer) as load:
            result, actual = self.encoder()(texts)
        self.assertEqual(load.call_count, 2)
        self.assertEqual(actual, lengths)
        self.assertEqual(result.device.type, "cpu")
        self.assertEqual(result.dtype, torch.float32)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)

    def test_one(self):
        self.compare("a person walks")

    def test_several_and_empty(self):
        self.compare(["a person walks", "A person waves with the right hand!", "  ", "A person walks."])

    def test_cache_hits_after_cleaning_and_across_workers(self):
        encoder = self.encoder()
        expected = encoder("a person walks")[0]
        with mock.patch.object(mt, "_encode", side_effect=AssertionError("reread weights")):
            encoder(["A person walks."])[0].zero_()
            self.assertTrue(torch.equal(encoder("a person walks")[0], expected))
            self.assertTrue(torch.equal(self.encoder()("  A person   walks. ")[0], expected))

    def test_it_stops_before_memory_is_gone(self):
        encoder = self.encoder()
        with mock.patch.object(mt, "_left", side_effect=[9., 1.2]), mock.patch.object(mt, "_load_layer", wraps=mt._load_layer) as load:
            with self.assertRaisesRegex(MemoryError, "Memory ran out.*Close other programs"):
                encoder("walks")
        self.assertEqual(load.call_count, 1)
        if os.name == "nt":
            self.assertGreater(mt._left(), 0)

    def test_revisions_and_broken_records(self):
        encoder = self.encoder()
        expected = encoder("walks")[0]
        path = encoder.store.path("Walks.")
        raw = path.read_bytes()
        for broken in (raw[:10], raw[:-1]+bytes([raw[-1]^1])):
            path.write_bytes(broken)
            self.assertTrue(torch.equal(self.encoder()("walks")[0], expected))
            self.assertEqual(path.read_bytes(), raw)
        for folder in self.folders.values():
            ref = folder.parents[1]/"refs/main"
            shutil.copytree(folder, folder.with_name("two"))
            ref.write_text("two", encoding="ascii")
            try:
                with mock.patch.object(mt, "_encode", wraps=mt._encode) as encode:
                    self.assertTrue(torch.equal(self.encoder()("walks")[0], expected))
                    encode.assert_called_once()
            finally:
                ref.write_text("one", encoding="ascii")

    def test_changed_files_under_the_same_revision_are_read_again(self):
        encoder = self.encoder()
        encoder("walks")
        weights = self.folders[mt.SUPERVISED]/"adapter_model.safetensors"
        saved = weights.stat()
        os.utime(weights, ns=(saved.st_atime_ns, saved.st_mtime_ns+10**9))
        try:
            with mock.patch.object(mt, "_encode", wraps=mt._encode) as encode:
                self.encoder()("walks")
                encode.assert_called_once()
        finally:
            os.utime(weights, ns=(saved.st_atime_ns, saved.st_mtime_ns))

    def test_a_file_that_is_cut_off_is_named_before_anything_is_read(self):
        weights = self.folders[mt.MNTP]/"adapter_model.safetensors"
        whole = weights.read_bytes()
        for left in (4, 60, len(whole)-10):
            with self.subTest(left=left):
                weights.write_bytes(whole[:left])
                try:
                    encoder, stages = self.encoder(), []
                    with self.assertRaisesRegex(ValueError, "adapter_model.safetensors .*Install the models again"):
                        encoder.prepare(["walks"], stages.append)
                finally:
                    weights.write_bytes(whole)
                self.assertEqual((stages, encoder.store.folder.exists()), ([], False))

    def test_the_end_of_memory_has_words_and_leaves_nothing_behind(self):
        load = mt._load_layer
        for text, error in (("walks", MemoryError()), ("waves", RuntimeError("[enforce fail at alloc_cpu.cpp:121] DefaultCPUAllocator: not enough memory: you tried to allocate 8 bytes."))):
            with self.subTest(error):
                encoder = self.encoder()

                def second(layer, number, *rest):
                    if number:
                        raise error
                    return load(layer, number, *rest)
                with mock.patch.object(mt, "_load_layer", second), self.assertRaisesRegex(MemoryError, "4 GiB.*Close other programs"):
                    encoder(text)
                self.assertFalse(encoder.store.path(text).exists())
                self.assertEqual(encoder(text)[0].shape, (1, WIDTH))

    def test_limit_and_failed_publication(self):
        encoder = self.encoder()
        with mock.patch.object(mt, "KEEP", 2):
            encoder(["walks", "waves", "person"])
        self.assertEqual(len(list(encoder.store.folder.glob("*.vec"))), 2)
        with mock.patch.object(Path, "replace", side_effect=PermissionError):
            self.assertEqual(encoder("hand")[0].shape, (1, WIDTH))
        self.assertEqual(len(list(encoder.store.folder.iterdir())), 2)

    def test_two_writers_publish_whole_records(self):
        stores = [self.encoder().store, self.encoder().store]
        vectors = [torch.full((WIDTH,), value) for value in (1., 2.)]
        with ThreadPoolExecutor(2) as pool:
            writes = [pool.submit(store.write, "Walks.", v) for store, v in zip(stores, vectors)]
            for write in writes:
                write.result()
        saved = stores[0].read("Walks.")
        self.assertTrue(any(torch.equal(saved, v) for v in vectors))
        self.assertEqual(list(stores[0].folder.iterdir()), [stores[0].path("Walks.")])

    def test_engine_prepares_all_segments_on_first_call(self):
        encoder = self.encoder()
        args = dict(segments=[dict(text="walks"), dict(text="waves")])
        with (mock.patch.object(mt, "TextEncoder", return_value=encoder),
              mock.patch("kimodo.load_model") as load,
              mock.patch.object(engine, "_generate_clip"),
              mock.patch.object(mt, "_encode", wraps=mt._encode) as encode):
            engine._generate(args, lambda stage: None, "cpu")
            load.assert_called_once_with(engine.DEFAULT, device="cpu", text_encoder=mock.ANY)
            callback = load.call_args.kwargs["text_encoder"]
            callback(["Walks."])
            callback(["Waves."])
            encode.assert_called_once()
            self.assertEqual(encode.call_args.args[1], ["Walks.", "Waves."])
