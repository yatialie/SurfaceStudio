import tempfile
import unittest
import json
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from surface.agent import Session
from surface.agent_geometry import surface_address,trace_band
from surface.distal import distal_reach
from surface.landmark_plan import check_contract,compare_arm,extent_options
from surface.language import chart
from surface.material import bake, ink_area_by_face, pen_image
from surface.export import bake_chart, export_model
from surface import asset
from surface.model import triangle_mesh
from surface.topology import Patch
from tests.controls import sleeves


class ReferencePlacement(unittest.TestCase):
    def test_matching_separate_fingers_extend_reach_but_an_unpaired_prop_does_not(self):
        tube=sleeves(((9,False),),n=16,rows=12)
        left=tube.xyz[:,[2,0,1]]+[12,0,0]
        hand=np.array([[72,-4,-2],[72,4,-2],[72,0,4],[85,0,0]],float)
        tet=np.array([[0,1,2],[0,3,1],[1,3,2],[2,3,0]])
        blocks=[(left,tube.triangles),(left*[-1,1,1],tube.triangles[:,::-1]),
                (hand,tet),(hand*[-1,1,1],tet[:,::-1]),(hand+[28,0,0],tet)]
        xyz=[];tri=[];off=0
        for v,t in blocks:
            xyz.append(v);tri.append(t+off);off+=len(v)
        root=Patch(triangle_mesh(np.vstack(xyz),np.vstack(tri)))
        result=distal_reach(root,root.component(0),[15,0,0],[1,0,0],[70,0,0],1)
        self.assertEqual(result["status"],"bilateral_envelope",result)
        self.assertTrue(result["useMeasuredTip"])
        self.assertEqual(result["surfaceTip"],[85,0,0])
        isolated=Patch(triangle_mesh(left,tube.triangles))
        unilateral=distal_reach(isolated,isolated,[15,0,0],[1,0,0],[60,0,0],1)
        self.assertFalse(unilateral["useMeasuredTip"])

    def test_independent_reference_and_rigid_frame(self):
        m=sleeves(((12,False),),n=16,rows=14)
        shoulder={"position":[0,0,8],"uncertainty":1.5}
        args={"axis":[0,0,1],"tip":[0,0,58],"component":0,"tip_uncertainty":1,"shoulder":"S"}
        plan=compare_arm(Patch(m),shoulder,args)
        self.assertEqual(len(plan["references"]),3)
        self.assertTrue(all("Mage" not in r["reference"] and "Seed" not in r["reference"] for r in plan["references"]))
        options=extent_options(plan)
        self.assertTrue(options)
        self.assertTrue(all(not check_contract(plan,p) for p in options))
        self.assertTrue(all(b[1]-b[0]<=a[1]-a[0]+1e-10 for a,b in zip(options,options[1:])))
        # Rotation, change of units and translation leave reference fractions unchanged.
        R=np.array([[0,0,1],[1,0,0],[0,1,0]])
        def x(p):return np.asarray(p)@R.T*7+[31,-75,30]
        n=R@args["axis"];shift=np.dot(n,[31,-75,30])
        other=compare_arm(Patch(triangle_mesh(x(m.xyz),m.triangles)),
                          {"position":x(shoulder["position"]).tolist(),"uncertainty":10.5},
                          {**args,"axis":n.tolist(),"tip":x(args["tip"]).tolist(),"tip_uncertainty":7})
        np.testing.assert_allclose((np.array(other["recommendedLimits"])-shift)/7,plan["recommendedLimits"])
        self.assertIn("start_outside_shoulder_interval",check_contract(plan,[21,22]))
        self.assertIn("insufficient_axial_coverage",check_contract(plan,[8,9]))

    def test_planned_edits_are_verifiable_and_keep_their_contract(self):
        with tempfile.TemporaryDirectory() as td:
            m=sleeves(((12,False),),n=18,rows=25)
            s=Session.create(m,Path(td)/"s","test")
            def call(k,a):
                e=s.call(k,a);self.assertTrue(e["ok"],e);return e["result"]
            call("mark_landmark",dict(name="S",component=0,position=[0,0,8],uncertainty=1,evidence="test"))
            call("compare_arm_references",dict(name="plan",component=0,axis=[0,0,1],tip=[0,0,58],
                                               shoulder="S",evidence="test"))
            args=dict(name="helix",plan="plan",outward=[1,0,0],turns=1,evidence="test")
            self.assertEqual(call("trace_from_plan",{**args,"limits":[17,18]})["status"],"placement_contract_failed")
            r=call("trace_from_plan",{**args,"maximize_extent":True})
            self.assertEqual(r["status"],"ok",r)
            self.assertGreaterEqual(r["preJointCellFraction"],.9)
            legacy=dict(name="helix",component=0,axis=[0,0,1],support=[1,40],
                        limits=[10,30],outward=[1,0,0],turns=1,evidence="test")
            self.assertEqual(call("trace_band",legacy)["status"],"existing_plan_contract")
            art=call("draw_brush",{"name":"stripe","width":48,"height":20,
                                  "strokes":[{"points":[[0,.5],[1,.5]],"color":"#ddddff","width":.3}]})
            call("paint_surface",dict(name="ink",art=art["art"],winding="helix",size=96,width_fraction=.5,
                                     base="#303045",metal=0,roughness=.9,ink_metal=.6,ink_roughness=.4))
            finish={"status":"completed","message":"test"}
            self.assertEqual(call("finish",finish)["status"],"verification_required")
            self.assertTrue(call("verify_paint",{"paint":"ink"})["referenceContractPassed"])
            self.assertEqual(call("finish",finish)["status"],"completed")


class OpenSurfaceCourse(unittest.TestCase):
    def verify_original_mesh(self,m,w):
        for pair in w.curve.segments:
            for p in pair:
                np.testing.assert_allclose(np.array(p["weights"])@m.xyz[m.triangles[p["face"]]],p["xyz"],atol=1e-8)
        for a,b in zip(w.curve.segments,w.curve.segments[1:]):
            end,start=a[1],b[0]
            self.assertTrue(end["face"]==start["face"] or surface_address(m,end)==surface_address(m,start))
            np.testing.assert_allclose(end["xyz"],start["xyz"],atol=1e-8)

    def test_open_helix_preserves_the_cut_in_both_directions(self):
        m=sleeves(((18,True),),n=16,rows=8);p=Patch(m)
        for sign in (-1,1):
            args=(p,[0,0,1],[0,60],[9.4,48.6],[1,0,0],sign)
            self.assertIsNone(trace_band(*args)[0])
            w,r=trace_band(*args,open_seam=True)
            self.assertEqual(r["status"],"ok",r)
            self.assertFalse(w.curve.closed)
            self.assertAlmostEqual(r["measuredTurns"],sign)
            self.assertEqual((r["sourceEdgesWelded"],r["crossSeamJumps"]),(0,0))
            self.verify_original_mesh(m,w)
            self.assertFalse(p.report["annulus"])
            self.assertEqual(p.report["boundaryLoops"],1)

    def test_unmatched_lips_and_a_flat_sheet_are_not_cylinders(self):
        n=14
        m=sleeves(((18,True),),n=n,rows=8)
        p=m.xyz.copy();p[n::n+1,1]+=.0001
        w,r=trace_band(Patch(triangle_mesh(p,m.triangles)),[0,0,1],[0,60],[10,50],[1,0,0],1,open_seam=True)
        self.assertIsNone(w);self.assertIn("boundary",r["reason"])
        m=triangle_mesh([[0,0,0],[10,0,0],[10,5,0],[0,5,0]],[[0,1,2],[0,2,3]])
        w,r=trace_band(Patch(m),[1,0,0],[-1,11],[1,9],[0,1,0],1,open_seam=True)
        self.assertIsNone(w)

    def test_twisted_lips_do_not_invent_a_missing_turn(self):
        m=sleeves(((18,True),),n=24,rows=10)
        p=m.xyz.copy();z=p[:,2];center=7*np.sin(np.pi*z/60)
        x=p[:,0]-center;y=p[:,1];a=z/60*1.2
        p[:,0]=center+x*np.cos(a)-y*np.sin(a);p[:,1]=x*np.sin(a)+y*np.cos(a)
        q=Patch(triangle_mesh(p,m.triangles))
        args=(q,[0,0,1],[0,60],[9,50],[1,0,0],-1)
        self.assertIsNone(trace_band(*args,open_seam=True)[0])
        w,r=trace_band(*args,open_seam=True,reverse_allowed=True)
        self.assertEqual(r["status"],"ok",r);self.assertEqual(r["turns"],1)
        self.assertAlmostEqual(r["measuredTurns"],1,delta=.002)
        self.verify_original_mesh(q.mesh,w)

    def test_export_keeps_open_surface_and_disables_periodic_texture_sampling(self):
        m=sleeves(((18,True),),n=16,rows=8);p=Patch(m)
        w,r=trace_band(p,[0,0,1],[0,60],[9.4,48.6],[1,0,0],1,open_seam=True)
        self.assertEqual(r["status"],"ok")
        ch=chart(w);m.records["uv"]={"source":"test","value":ch}
        intent={"axis":[0,0,1],"limits":[9.4,48.6],"turns":r["turns"],"report":r}
        brush=pen_image(64,32,[{"points":[[.02,.5],[.5,.3],[.98,.5]],"width":.2,"color":"#ffe9d2"}])
        paint=bake(m,ch,intent,brush,size=128,width_fraction=.5,base="#221133",metal=0,roughness=.8,
                   ink_metal=.8,ink_roughness=.3,relief=.2)
        paint.update(chart="uv",chartDigest=asset.chart_digest(ch),winding="course")
        m.records["art"]={"source":"test","value":paint}
        area,bounds=ink_area_by_face(m,ch,intent,paint)
        self.assertTrue(paint["openSeam"]);self.assertGreater(area.sum(),0)
        self.assertTrue(9.4<=bounds[0]<bounds[1]<=48.6)
        self.assertGreater(np.asarray(Image.open(BytesIO(paint["mask"]))).max(),0)
        local=bake_chart(m,"uv",True)
        self.assertFalse(Patch(local).report["annulus"])
        self.assertEqual(Patch(local).report["boundaryLoops"],1)
        with tempfile.TemporaryDirectory() as td:
            out=Path(td)/"open.glb";export_model(m,out,"uv",paint_name="art")
            raw=out.read_bytes();doc=json.loads(raw[20:20+int.from_bytes(raw[12:16],"little")])
            self.assertEqual(doc["samplers"][0]["wrapT"],33071)
