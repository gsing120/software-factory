import math, tempfile, unittest
from fractions import Fraction
from pathlib import Path
from software_factory import head_morph as hm
from software_factory import multiview as mv

class HeadFine2(unittest.TestCase):
    def test_g2_joint_bind_pose(self):
        j=hm.joint_positions_bind_pose([(0,0,0),(1,0,0)],[[(0,1,0),(0,0,2)]],[0.5])
        self.assertEqual(j,[(0,0.5,0),(1,0,1.0)])
    def test_g5_frames_roundtrip(self):
        B=hm.axis_angle_to_rotation_matrix((0,0,math.pi/2))
        w=hm.convert_joint_rotation((1,0,0),B,from_frame="bone",to_frame="world")
        self.assertAlmostEqual(w[1],1.0); self.assertAlmostEqual(w[0],0.0)
        back=hm.convert_joint_rotation(w,B,from_frame=hm.JointRotationFrame.WORLD,to_frame="bone")
        self.assertAlmostEqual(back[0],1.0)
        with self.assertRaises(ValueError): hm.convert_joint_rotation((1,0,0),((2,0,0),(0,1,0),(0,0,1)),from_frame="bone",to_frame="world")
    def test_g6_pose_correctives_identity_zero_and_rotation(self):
        basis=[[[0.0]*9,[0.0]*9,[0.0]*9]]
        basis[0][0][1]=1.0  # x offset from R[0][1]
        self.assertEqual(hm.pose_corrective_offsets([((1,0,0),(0,1,0),(0,0,1))],basis),[(0.0,0.0,0.0)])
        R=hm.axis_angle_to_rotation_matrix((0,0,math.pi/2))
        off=hm.apply_pose_correctives([(0,0,0)],[R],basis)
        self.assertAlmostEqual(off[0][0],-1.0)
    def test_g7_swing_twist_recompose_and_taylor(self):
        for rv in [(0.3,-0.2,0.9),(1e-4,0.0,2e-4),(0.0,0.0,0.0)]:
            swing,twist,ang=hm.swing_twist_decomposition(rv,(0,0,1))
            # recompose R_swing @ R_twist == R_rv
            Rs=hm.axis_angle_to_rotation_matrix(swing); Rt=hm.axis_angle_to_rotation_matrix(twist)
            R=hm.axis_angle_to_rotation_matrix(rv)
            for i in range(3):
                for j in range(3):
                    self.assertAlmostEqual(sum(Rs[i][k]*Rt[k][j] for k in range(3)),R[i][j],places=6)
            self.assertAlmostEqual(twist[2],ang)
    def test_g9_prune(self):
        r=hm.prune_vertices([(0,0,0),(1,0,0),(0,1,0),(9,9,9)],[(0,1,2),(1,3,2)],[True,True,True,False],
                            uvs=[(0,0),(1,0),(0,1),(1,1)],vertex_groups={"skin":[1,1,0,0]})
        self.assertEqual(r["triangles"],[(0,1,2)]); self.assertEqual(r["dropped_faces"],1)
        self.assertEqual(len(r["uvs"]),3); self.assertEqual(r["vertex_groups"]["skin"],[1,1,0])
        r2=hm.prune_vertices([(0,0,0),(1,0,0)],[],[1]); self.assertEqual(r2["remap"],{1:0})
    def test_g11_schema_and_convert(self):
        ok,errs=hm.validate_morph_schema({"schema_version":"gnm-2","identity":[0]*64,"expression":[0]*32})
        self.assertTrue(ok,errs)
        ok,errs=hm.validate_morph_schema({"schema_version":"gnm-2","identity":[0]*3,"expression":[0]*32})
        self.assertFalse(ok)
        up=hm.convert_coefficients([1.0]*64,from_version="gnm-2",to_version="gnm-3")
        self.assertEqual(len(up),128); self.assertEqual(up[64],0.0)
        down=hm.convert_coefficients(up,from_version="gnm-3",to_version="gnm-2",std_scale=2.0)
        self.assertEqual(down,[2.0]*64)
    def test_g16_region_colors(self):
        cols=hm.vertex_colors_for_regions(["skin","teeth_upper","tongue","eye_sclera_l"])
        self.assertEqual(cols[0],hm.REGION_VERTEX_COLORS["skin"])
        self.assertNotEqual(cols[1],cols[2])
        self.assertTrue(all(0<=c<=1 for col in hm.vertex_colors_for_regions(["skin"],normalize=True) for c in col))
    def test_g28_camera_conversions(self):
        w2c=((1,0,0,0),(0,1,0,0),(0,0,1,-3),(0,0,0,1))
        gl=hm.opencv_extrinsics_to_opengl(w2c)
        self.assertEqual(gl[1][1],-1.0); self.assertEqual(gl[2][3],3.0)
        self.assertEqual(hm.opengl_extrinsics_to_opencv(gl),tuple(tuple(float(v) for v in r) for r in w2c))
        P=hm.projection_matrix_from_intrinsics(500,500,320,240,640,480,0.1,100)
        intr=hm.intrinsics_from_projection_matrix(P,640,480)
        self.assertAlmostEqual(intr["fx"],500); self.assertAlmostEqual(intr["cy"],240)
    def test_g31_g32_roi_pinhole(self):
        roi=hm.roi_from_points([(10,20),(110,120)],margin_frac=0.0)
        T=hm.source_to_roi_transform(roi,(50,50)); inv=hm.roi_to_source_transform(roi,(50,50))
        self.assertEqual(hm.apply_affine_2x3(T,(10,20)),(0.0,0.0))
        self.assertEqual(hm.apply_affine_2x3(inv,hm.apply_affine_2x3(T,(60,70))),(60.0,70.0))
        cam=hm.PinholeIntrinsics.from_focal_mm(36,36,640,480)
        self.assertAlmostEqual(cam.fx,640)
        cropped=cam.crop(roi,(50,50))
        self.assertAlmostEqual(cropped.cx,(320-10)*0.5)
        px=cam.project((0.1,0.0,1.0)); self.assertAlmostEqual(cam.unproject(px,1.0)[0],0.1)
    def test_g33_sliding_nms(self):
        wins=hm.sliding_window_rois((100,100),(50,50),stride=(50,50),scales=(1.0,2.0))
        self.assertTrue(any(w.width==100 for w in wins)); self.assertTrue(all(w.x1<=100 for w in wins))
        a,b,c=hm.Rectangle(0,0,10,10),hm.Rectangle(1,1,11,11),hm.Rectangle(50,50,60,60)
        self.assertGreater(hm.box_iou(a,b),0.6); self.assertEqual(hm.box_ios(a,a),1.0)
        self.assertEqual(hm.non_max_suppression([a,b,c],[0.9,0.8,0.7]),[0,2])
    def test_g35_tracker(self):
        ct=hm.ConfidenceTracker()
        for s in [0.1]*5: self.assertTrue(ct.update(s)[0])
        self.assertFalse(ct.update(5.0)[0])
        tr=hm.LandmarkTracker(confirm_hits=2)
        r1=tr.update([(50,50),(60,60)],0.1,image_size=(200,200)); self.assertEqual(r1["state"],"tentative")
        r2=tr.update([(51,51),(61,61)],0.1,image_size=(200,200)); self.assertEqual(r2["state"],"confirmed")
        for _ in range(7): r=tr.update([],0.1)
        self.assertEqual(r["state"],"lost")

class MultiviewFine2(unittest.TestCase):
    def test_f11_canonical_fps(self):
        ts=[i*1001/30000 for i in range(30)]
        best=mv.choose_canonical_fps(ts)
        self.assertEqual(best["fps"],Fraction(30000,1001)); self.assertEqual(best["duplicate_slots"],0)
        best24=mv.choose_canonical_fps([i/24 for i in range(24)])
        self.assertEqual(best24["fps"],Fraction(24,1))
    def test_f14_skeleton_and_height(self):
        joints={"pelvis":(50,60,2),"spine":(50,50,2),"chest":(50,40,2),"neck":(50,32,2),"head":(50,24,2),
                "hip_l":(44,62,2),"knee_l":(44,82,2),"ankle_l":(44,102,2),
                "hip_r":(56,62,2),"knee_r":(56,82,2),"ankle_r":(56,102,2)}
        buf=mv.render_skeleton_2d(joints,100,120)
        self.assertEqual(len(buf),100*120*4); self.assertTrue(any(buf[3::4]))
        h=mv.estimate_body_height(joints); self.assertGreater(h,70)
        j3={k:(v[0]/100,0,1.8-v[1]/100) for k,v in joints.items()}
        self.assertGreater(mv.estimate_body_height(j3),0.7)
    def test_f17_run_request_forward_only(self):
        with tempfile.TemporaryDirectory() as d:
            src=Path(d)/"src.mp4"; src.write_bytes(b"x"); ref=Path(d)/"r.png"; ref.write_bytes(b"y")
            out=Path(d)/"out"
            p=mv.save_run_request(out,src,references=[ref],options={"steps":10})
            self.assertTrue(p.exists())
            self.assertEqual(mv.read_run_request(out)["options"]["steps"],10)
            mv.save_run_request(out,src,references=[ref],options={"steps":10})  # identical ok
            with self.assertRaises(mv.MultiviewContractError):
                mv.save_run_request(out,src,references=[ref],options={"steps":11})
            od=mv.OutputDirectory(Path(d)/"out2",src)
            with self.assertRaises(mv.MultiviewContractError): od.product_path("../escape")
    def test_f27_hull_init_knn_velocity(self):
        pts=[(0,0,0),(1,0,0),(0,1,0),(0,0,1)]
        init=mv.initialize_from_hull(pts,previous_points=[(-0.1,0,0),(1,0,0),(0,1,0),(0,0,1)],k=2,dt=0.5)
        self.assertEqual(len(init),4); self.assertGreater(init[0]["scale"],0)
        self.assertAlmostEqual(init[0]["velocity"][0],0.2)
        self.assertAlmostEqual(math.exp(init[0]["log_scale"]),init[0]["scale"])
    def test_f32_pipeline_lifecycle(self):
        with tempfile.TemporaryDirectory() as d:
            lc=mv.PipelineLifecycle(d,"fp1"); lc.begin()
            self.assertEqual(lc.next_stage(),"capture")
            (Path(d)/"prod.txt").write_text("x")
            lc.checkpoint("capture",products=["prod.txt"])
            lc2=mv.PipelineLifecycle(d,"fp1"); lc2.begin()
            self.assertEqual(lc2.next_stage(),"carve")
            with self.assertRaises(mv.MultiviewContractError): mv.PipelineLifecycle(d,"other").begin()
            self.assertEqual(lc2.cleanup_products(),["prod.txt"])
            for s in ("carve","train","export"): lc2.checkpoint(s)
            lc2.complete(); self.assertFalse((Path(d)/".restart.json").exists())

if __name__=="__main__": unittest.main()
