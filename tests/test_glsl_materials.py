import unittest
from software_factory.glsl_materials import BODIES, manifest, shader, validate
class TestGlslMaterials(unittest.TestCase):
    def test_all_materials(self):
        self.assertEqual(set(BODIES),{"skin","cloth","hair","organ","fog","light","mechanical"})
        self.assertEqual(validate(),[])
    def test_manifest_hashes_unique(self):
        m=manifest(); self.assertEqual(len({v["sha256"] for v in m.values()}),7)
        for v in m.values(): self.assertGreater(v["bytes"],500)
    def test_unknown(self):
        with self.assertRaises(KeyError): shader("nope")
if __name__=="__main__": unittest.main()
