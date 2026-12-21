import unittest
from software_factory.neural_deform import *
from software_factory.cloth_tear import make_hoodie_panel
class T(unittest.TestCase):
 def test_colliders_no_penetration(self):
  for c in [Collider("sphere",(0,0,0),.2),Collider("box",(0,0,0),half=(.2,.2,.2)),Collider("capsule",(0,0,0),.1)]:
   q=c.project((0.01,0.02,0)); self.assertLess(c.penetration(q),1e-6)
 def test_train_beats_zero(self):
  m,met=train_tiny(epochs=80); self.assertLess(met["heldout_rmse"],met["zero_baseline_rmse"])
 def test_step_no_tear_no_pen(self):
  c=make_hoodie_panel(12,14); nd=NeuralDeform(colliders=[Collider("sphere",(0,.1,-.18),.15)])
  for _ in range(10): r=nd.step(c)
  self.assertEqual(r["max_penetration"],0.0); self.assertTrue(0<=r["fracture_risk"]<=1)
 def test_soft_organ(self):
  pts=[(1,0,0),(-1,0,0),(0,1,0),(0,-1,0)]; out=soft_organ_step(pts,(0,0,0),0.5)
  self.assertEqual(len(out),4)
if __name__=="__main__": unittest.main()
