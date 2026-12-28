"""Tests for nvembed-server.py's idle unload.

torch, transformers and safetensors are stubbed and the model is a fake, so this loads no weights
and needs nothing installed:

    python3 scripts/test_nvembed_idle.py
"""

import importlib.util
import json
import sys
import threading
import time
import types
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

IDLE = 0.15


def import_server():
    torch = mock.MagicMock()
    torch.nn.Module = object
    modules = {
        "torch": torch,
        "torch.nn": torch.nn,
        "torch.nn.functional": torch.nn.functional,
        "safetensors": mock.MagicMock(),
        "safetensors.torch": mock.MagicMock(),
        "transformers": mock.MagicMock(),
        "transformers.dynamic_module_utils": mock.MagicMock(),
        "transformers.modeling_outputs": mock.MagicMock(),
    }
    path = Path(__file__).with_name("nvembed-server.py")
    spec = importlib.util.spec_from_file_location("nvembed_server", path)
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, modules):
        spec.loader.exec_module(module)
    return module


server = import_server()


class FakeModel:
    tokenizer = staticmethod(lambda text, add_special_tokens: {"input_ids": text.split()})


class FakeEncoder(server.Encoder):
    """Encodes to [1.0] a text; records a batch that ran without weights."""

    def __init__(self, idle_unload):
        self.ran_unloaded = False
        super().__init__(idle_unload)

    def encode_jobs(self, jobs):
        self.ran_unloaded |= self.model is None
        for job in jobs:
            job.vectors = [[1.0] for _ in job.parts]


def wait_until(check, seconds=5):
    deadline = time.monotonic() + seconds
    while not check():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.005)
    return True


class IdleUnload(unittest.TestCase):
    def setUp(self):
        self.loads = 0
        self.fail_next_load = False
        self.load_seconds = 0.0

        def load_model():
            if self.fail_next_load:
                self.fail_next_load = False
                raise RuntimeError("no memory")
            time.sleep(self.load_seconds)
            self.loads += 1
            return FakeModel(), "cpu"

        self.print = mock.Mock()
        for target, value in (("load_model", load_model), ("print", self.print)):
            patch = mock.patch.object(server, target, value, create=True)
            patch.start()
            self.addCleanup(patch.stop)

    def test_off_by_default_keeps_the_weights(self):
        encoder = FakeEncoder(server.idle_unload_seconds(None))
        time.sleep(IDLE * 2)
        self.assertTrue(encoder.loaded)
        self.assertEqual(self.loads, 1)

    def test_unloads_when_idle_and_reloads_on_the_next_request(self):
        encoder = FakeEncoder(IDLE)
        self.assertTrue(wait_until(lambda: not encoder.loaded))
        self.assertEqual(encoder.embed(["a", "b"]).vectors, [[1.0], [1.0]])
        self.assertTrue(encoder.loaded)
        self.assertEqual(self.loads, 2)

    def test_concurrent_requests_on_an_unloaded_model_share_one_reload(self):
        encoder = FakeEncoder(IDLE)
        self.assertTrue(wait_until(lambda: not encoder.loaded))
        self.load_seconds = 0.1
        answers = []
        threads = [
            threading.Thread(target=lambda: answers.append(encoder.embed(["x"]).vectors)) for _ in range(16)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(5)
        self.assertEqual(answers, [[[1.0]]] * 16)
        self.assertEqual(self.loads, 2)
        self.assertFalse(encoder.ran_unloaded)

    def test_requests_racing_the_unload_are_all_answered(self):
        encoder = FakeEncoder(0.002)
        for _ in range(150):
            self.assertEqual(encoder.embed(["x"]).vectors, [[1.0]])
            time.sleep(0.002)
        self.assertFalse(encoder.ran_unloaded)
        self.assertGreater(self.loads, 1, "the race never happened")

    def test_a_failed_reload_fails_its_request_and_the_next_one_retries(self):
        encoder = FakeEncoder(IDLE)
        self.assertTrue(wait_until(lambda: not encoder.loaded))
        self.fail_next_load = True
        with self.assertRaisesRegex(RuntimeError, "no memory"):
            encoder.embed(["x"])
        self.assertEqual(encoder.embed(["x"]).vectors, [[1.0]])

    def test_a_full_log_disk_does_not_stop_the_worker(self):
        self.print.side_effect = OSError(28, "No space left on device")
        encoder = FakeEncoder(IDLE)
        self.assertTrue(wait_until(lambda: not encoder.loaded))
        self.assertTrue(wait_until(lambda: self.print.called))
        self.assertEqual(encoder.embed(["x"]).vectors, [[1.0]])

    def test_health_models_and_tokenize_neither_hold_nor_reload_the_weights(self):
        encoder = FakeEncoder(IDLE)
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        url = f"http://127.0.0.1:{httpd.server_address[1]}"

        def ask(path, body=None):
            data = None if body is None else json.dumps(body).encode()
            with urllib.request.urlopen(url + path, data, timeout=5) as reply:
                return json.load(reply)

        def poll():
            ask("/v1/models")
            ask("/tokenize", {"content": "a b"})
            return not ask("/health")["loaded"]

        with mock.patch.object(server, "ENCODER", encoder):
            self.assertTrue(wait_until(poll), "polling kept the weights loaded")
            poll()
            self.assertEqual(self.loads, 1)
            self.assertEqual(len(ask("/v1/embeddings", {"input": "x"})["data"]), 1)
            self.assertTrue(ask("/health")["loaded"])

    def test_a_bad_window_is_refused(self):
        for raw in ("soon", "-1", "inf", "nan"):
            with self.subTest(raw=raw), self.assertRaises(SystemExit):
                server.idle_unload_seconds(raw)
        self.assertEqual(server.idle_unload_seconds("1800"), 1800)


if __name__ == "__main__":
    unittest.main()
