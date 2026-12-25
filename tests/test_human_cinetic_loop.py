import unittest
from software_factory import human_skin as hs

class CineticLoopDec23(unittest.TestCase):
    def test_winners_in_portrait_not_look(self):
        self.assertEqual(hs.PORTRAIT["sss_mm"], "1.5 0.5 0.28")
        self.assertLess(hs.PORTRAIT["blush"], hs.LOOK["blush"])
        self.assertNotIn("sss_mm", hs.LOOK)  # talking clip untouched
    def test_temple_collar_direction(self):
        self.assertLess(hs.PORTRAIT["crop_frizz_mm"], 0.10)
        self.assertLess(hs.PORTRAIT["rib_cavity"], 0.3)
        self.assertLess(hs.PORTRAIT["lock_sheen"], 1.0)
if __name__ == "__main__":
    unittest.main()
