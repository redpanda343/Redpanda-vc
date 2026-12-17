import unittest
from unittest.mock import patch

from shared.tpu_allocator import preload_tcmalloc


@patch("shared.tpu_allocator.sys.platform", "linux")
@patch("shared.tpu_allocator.ctypes.util.find_library", return_value="libtcmalloc_minimal.so.4")
class TPUAllocatorTests(unittest.TestCase):
    def test_preserves_existing_preloads_and_is_idempotent(self, find):
        env = {"LD_PRELOAD": "libother.so"}
        preload_tcmalloc(env)
        preload_tcmalloc(env)
        self.assertEqual(env["LD_PRELOAD"], "libtcmalloc_minimal.so.4:libother.so")
        find.assert_called_once_with("tcmalloc_minimal")

    def test_does_not_mix_allocators_or_override_opt_out(self, find):
        for env in ({"LD_PRELOAD": "libjemalloc.so"}, {"RVC_TPU_TCMALLOC": "0"}):
            before = env.copy()
            preload_tcmalloc(env)
            self.assertEqual(before, env)
        find.assert_not_called()

    def test_missing_allocator_is_optional(self, find):
        find.return_value = None
        env = {}
        preload_tcmalloc(env)
        self.assertNotIn("LD_PRELOAD", env)
