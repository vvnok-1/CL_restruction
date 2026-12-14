"""Independent analytic sphere projections; run: python -m unittest -v."""
from dataclasses import replace
import unittest

import numpy as np
from scipy import fft

from reconstruct_ji import (
    Geometry, samples, coverage, refdk, mask_v0, fourier_l0, rebin_grid,
)


def project_spheres(g, spheres):
    """Line lengths through solid spheres, no reuse of the rebin projector."""
    result=np.zeros((g.n,g.nv,g.nu),np.float32)
    u=(np.arange(g.nu)-(g.nu-1)/2)*g.du+g.col_offset
    v=((g.nv-1)/2-np.arange(g.nv))*g.dv+g.row_up_offset
    sin,cos=np.sin(g.tilt),np.cos(g.tilt)
    for iv in range(g.n):
        theta=g.phase+iv*g.step
        r=np.array([np.cos(theta),np.sin(theta),0.])
        t=np.array([-r[1],r[0],0.])
        ez=np.array([0.,0.,1.])
        S=g.R*r+g.H*ez
        normal=-(sin*r+cos*ez)
        up=-cos*r+sin*ez
        vec=g.sdd*normal+u[None,:,None]*t+v[:,None,None]*up
        vec/=np.linalg.norm(vec,axis=-1,keepdims=True)
        for center,radius,mu in spheres:
            a=np.array(center)-S
            along=vec@a
            squared=np.sum((a-along[...,None]*vec)**2,axis=-1)
            result[iv]+=2*mu*np.sqrt(np.maximum(radius**2-squared,0))
    return result


class Pipeline(unittest.TestCase):
    def setUp(self):
        self.g=Geometry(110,240,np.deg2rad(45),1.35,1.15,60,58,120,1.2,-1.4)

    def test_virtual_origin_and_offsets(self):
        g=self.g
        sig,ss,row,col,shift,slope=rebin_grid(g,0.65)
        i,j=len(sig)//2,len(ss)//2
        self.assertAlmostEqual(row[i,j],(g.nv-1)/2+g.row_up_offset/g.dv)
        self.assertAlmostEqual(col[i,j],(g.nu-1)/2-g.col_offset/g.du)
        self.assertAlmostEqual(slope[i,j],1.)
        self.assertAlmostEqual(shift[i,j],0.)
        self.assertGreater(coverage(g,18,10),1)
        self.assertLess(coverage(g,60,12),0)

    def test_marker_and_angle_reversal(self):
        g=self.g
        spheres=[((2.5,-3.25,1.5),2.2,1.),((-4.,3.,-1.5),1.5,.65)]
        x,z=samples(18,.65),samples(10,.65)
        data=project_spheres(g,spheres)
        f,missing=refdk(g,data,(x,x,z),.55,quiet=True)
        self.assertEqual(missing,0)
        rev=replace(g,sense=-1)
        f2,_=refdk(rev,data[np.r_[0,np.arange(g.n-1,0,-1)]],(x,x,z),.55,quiet=True)
        np.testing.assert_allclose(f,f2,rtol=3e-4,atol=3e-6)
        iz,iy,ix=np.unravel_index(np.argmax(f),f.shape)
        peak=np.array((x[ix],x[iy],z[iz]))
        self.assertLess(np.linalg.norm(peak[:2]-np.array(spheres[0][0][:2])),0.7)
        self.assertGreater(f.max(),.45)
        self.assertLess(f.max(),1.55)
        Z,Y,X=np.meshgrid(z,x,x,indexing="ij")
        centers=[]
        for center,radius,mu in spheres:
            dx,dy,dz=(X-center[0],Y-center[1],Z-center[2])
            weight=np.clip(f-(.38 if mu>.9 else .13),0,None)*(dx**2+dy**2<radius**2)
            centroid=np.array([(q*weight).sum()/weight.sum() for q in (X,Y,Z)])
            self.assertLess(np.linalg.norm(centroid-center),0.55)
            self.assertGreater(f[dx**2+dy**2+dz**2<(radius*.8)**2].mean(),.15)
            centers.append(np.round(centroid,3).tolist())
        print(f"marker centroids xyz={centers}; Re-FDK maximum {f.max():.4f}")

    def test_l0_and_spectrum(self):
        g=self.g
        rng=np.random.default_rng(38)
        original=rng.normal(.3,.08,(9,17,19)).astype(np.float32)
        mask=mask_v0(original.shape,1,g,7,3.5)
        self.assertFalse(mask[1,0,0])
        self.assertTrue(mask[0].all())
        f,tv,history=fourier_l0(original,mask,max_iter=4,tv_weight=.01,quiet=True)
        self.assertEqual(f.shape,original.shape)
        self.assertEqual(tv.shape,original.shape)
        self.assertEqual(len(history),4)
        np.testing.assert_allclose(fft.rfftn(f)[mask],fft.rfftn(original)[mask],atol=3e-5)
        self.assertTrue(np.all(np.isfinite(tv)))
        self.assertAlmostEqual(float(tv.mean()),float(f.mean()),places=5)
        constant=np.full(original.shape,.27,np.float32)
        ff,_,hist=fourier_l0(constant,mask,max_iter=9,quiet=True)
        self.assertEqual(len(hist),3)
        np.testing.assert_allclose(ff,constant,atol=1e-6)

    def test_entry_point_from_tiffs(self):
        import json
        import os
        import subprocess
        import sys
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from PIL import Image

        g=replace(self.g,n=32,du=1.6,dv=1.6,nu=40,nv=40)
        data=project_spheres(g,[((1.4,-1.3,.8),1.5,.2)])
        frames=np.round(50000*np.exp(-data)).astype(np.uint16)
        with TemporaryDirectory() as work:
            d=Path(work)
            out=d/"outputs"
            (d/"mock.pca").write_text(
                f"[Geometry]\nFOD={g.sod}\nFDD={g.sdd}\nTilt=45\n"
                f"cx={(2*g.nu-1)/2+g.col_offset/(g.du/2)}\n"
                f"cy={(2*g.nv-1)/2+g.row_up_offset/(g.dv/2)}\n"
                f"[CT]\nNumberImages={g.n}\nStartImg=1\nRotationSector=360\n"
                f"[Image]\nDimX={2*g.nu}\nDimY={2*g.nv}\nFreeRay=50000\n"
                f"[Detector]\nPixelsizeX={g.du/2}\nPixelsizeY={g.dv/2}\n")
            for i,frame in enumerate(frames,1):
                Image.fromarray(frame.repeat(2,axis=0).repeat(2,axis=1)).save(d/f"20250612_keyboard_{i:05d}.tif")
            voxel = g.du * g.sod / g.sdd
            baseline_shape = (int(np.ceil(12 / voxel)),) + (int(np.ceil(50 / voxel)),) * 2
            baseline = d/"cgls.npy"
            np.save(baseline, np.zeros(baseline_shape, dtype=np.float32))
            cp=subprocess.run([sys.executable,str(Path(__file__).with_name("reconstruct_ji.py")),
                               "--data",str(d),"--out",str(out),"--bin","2","--roi-mm","12",
                               "--depth-mm","6","--voxel-mm","0.8","--iterations","4",
                               "--tv-weight","0.01","--preview","--xy-z-mm","0.9",
                               "--baseline-volume",str(baseline),"--baseline-label","CGLS"],
                              capture_output=True,text=True,env={**os.environ,"MPLCONFIGDIR":str(d)})
            self.assertEqual(cp.returncode,0,cp.stdout+cp.stderr)
            for name in ("refdk","fourier_l0","fourier_l0_tv","v0_rfft","baseline_roi"):
                self.assertTrue(np.isfinite(np.load(out/(name+".npy"))).all())
            run = json.loads((out/"run.json").read_text(encoding="utf-8"))
            self.assertAlmostEqual(run["preview_xy_z_mm"], 0.8)
            self.assertTrue((out/"comparison.png").stat().st_size>1000)

    def test_sart_ray_lengths_and_exterior(self):
        try:
            from sart_l0 import trace_view
        except ModuleNotFoundError as exc:
            if exc.name == "numba":
                self.skipTest("CPU SART needs numba")
            raise
        shape = np.array([3, 3, 3])
        outer_shape = np.array([5, 5, 5])
        exterior = np.ones((5, 5, 5), np.float32)
        exterior[1:4, 1:4, 1:4] = 0
        source = np.array([-10., 0., 0.])
        rays = np.array([[1., 0., 0.], [0., 1., 0.]])
        indices, lengths, rows, background = trace_view(
            source, rays, shape, 1., exterior.ravel(), outer_shape)
        np.testing.assert_array_equal(indices, [12, 13, 14])
        np.testing.assert_allclose(lengths, [1, 1, 1])
        np.testing.assert_array_equal(rows, [0, 3, 3])
        np.testing.assert_allclose(background, [2, 0])

    def test_sart_reduces_projection_error(self):
        try:
            from sart_l0 import prepare_sart, sart_l0
        except ModuleNotFoundError as exc:
            if exc.name == "numba":
                self.skipTest("CPU SART needs numba")
            raise
        g = replace(self.g, n=4, nu=14, nv=14, col_offset=0, row_up_offset=0)
        shape = (5, 7, 7)
        views = prepare_sart(g, np.zeros((g.n, g.nv, g.nu), np.float32), shape, 1.)
        truth = np.full(shape, .5, np.float32)
        for matrix, _, target, _, _ in views:
            target[:] = matrix @ truth.ravel()
        start = np.zeros(shape, np.float32)
        result, history, times = sart_l0(start, views, .0025, 2, 2, 5., .5)
        self.assertEqual(len(history), 2)
        self.assertEqual(len(times), 2)
        for matrix, _, target, _, _ in views:
            self.assertLess(np.linalg.norm(matrix @ result.ravel() - target),
                            np.linalg.norm(target) / 2)


if __name__=="__main__":
    unittest.main()
