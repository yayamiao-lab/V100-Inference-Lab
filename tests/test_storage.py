from decimal import Decimal as D
import unittest

from tools.storage import read_packs, rows, scenario


class StorageTests(unittest.TestCase):
    def test_native_identity_and_block_scales(self):
        native = read_packs()["native"]
        self.assertEqual(scenario(native, D("4.25")), native)
        params, size = native["routed"]
        self.assertEqual(size * 8, params * D("4.25"))

    def test_routed_substitution(self):
        native = read_packs()["native"]
        updated = scenario(native, D("4.5"))
        for k in ("engram_table", "shared", "router"):
            self.assertEqual(updated[k], native[k])
        for k in ("routed", "core_no_table", "text_with_table", "all_indexed"):
            self.assertEqual(updated[k][0], native[k][0])
            self.assertEqual(updated[k][1] - native[k][1], native["routed"][0] / 32)
        with self.assertRaises(ValueError):
            scenario(native, D("0"))

    def test_table_and_both_copies(self):
        data = {name: r for name, _, r in rows()}
        self.assertEqual(len(data), 8)
        for r in data.values():
            for index in (0, 1):
                self.assertEqual(r["text_with_table"][index],
                                 r["core_no_table"][index] + r["engram_table"][index])
        self.assertEqual(data["NVFP4 + full FP16"]["routed"][1],
                         data["NVFP4"]["routed"][1] + data["FP16"]["routed"][1])


if __name__ == "__main__":
    unittest.main()
