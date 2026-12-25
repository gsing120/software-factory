import unittest
from pathlib import Path
from software_factory import human_skin as hs
ROOT = Path(__file__).resolve().parents[1]
class FatPoresLines(unittest.TestCase):
    def test_identity_defaults(self):
        self.assertEqual(hs.LOOK["fat_map"], 1.0)          # portrait + talking share
        self.assertEqual(hs.PORTRAIT["lines4"], 1.0)       # was missing: no rest lines
        for i in range(8): self.assertIn(f"pull{i}", hs.PORTRAIT)
    def test_kernel_has_fat_map_and_marionette(self):
        h = (ROOT / "native/rattle_pt/skin2.h").read_text()
        for token in ("fat_at", "FAT_MAP", "marionette", "periorbital"):
            self.assertIn(token, h)
if __name__ == "__main__": unittest.main()
