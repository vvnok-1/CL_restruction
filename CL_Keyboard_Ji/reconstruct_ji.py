"""Ji et al. Re-FDK + Fourier-L0 for the LUT keyboard (CPU reference)."""
import argparse
import configparser
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import fft, ndimage


@dataclass(frozen=True)
class Geometry:
    sod: float
    sdd: float
    tilt: float                 # radians from +z to origin-to-source
    du: float                   # binned horizontal pixel spacing (mm)
    dv: float                   # binned vertical pixel spacing (mm)
    nu: int
    nv: int
    n: int
    col_offset: float = 0.0     # panel-center displacement along +tangent
    row_up_offset: float = 0.0  # panel-center displacement along physical up
    sense: int = 1              # physical source angle step, opposite CIL angle
    phase: float = -np.pi/2

    @property
    def R(self):
        return self.sod*np.sin(self.tilt)

    @property
    def H(self):
        return self.sod*np.cos(self.tilt)

    @property
    def step(self):
        return self.sense*2*np.pi/self.n


def pix(g, r, t, z, offsets=True):
    """Project a point in a source-relative basis into (top-down row, col)."""
    sin, cos = np.sin(g.tilt), np.cos(g.tilt)
    depth = g.sod - r*sin - z*cos
    scale = g.sdd/depth
    u = scale*t
    up = scale*(-r*cos + z*sin)
    if offsets:
        u = u-g.col_offset
        up = up-g.row_up_offset
    return (g.nv-1)/2-up/g.dv, (g.nu-1)/2+u/g.du


def read_keyboard(a):
    try:
        from tifffile import imread
    except ImportError:
        from PIL import Image

        def imread(path):
            with Image.open(path) as frame:
                return np.asarray(frame)

    paths = sorted(a.data.glob("*.pca"))
    if len(paths) != 1:
        raise ValueError("需要且只应有一个 .pca 文件")
    cp = configparser.ConfigParser()
    with paths[0].open(encoding="utf-8-sig") as stream:
        cp.read_file(stream)
    g, ct, im, d = (cp[key] for key in ("Geometry","CT","Image","Detector"))
    w, h, n = im.getint("DimX"), im.getint("DimY"), ct.getint("NumberImages")
    start = ct.getint("StartImg")
    px, py = d.getfloat("PixelsizeX"), d.getfloat("PixelsizeY")
    sod, sdd = g.getfloat("FOD"), g.getfloat("FDD")
    fr = im.getfloat("FreeRay")
    tilt = np.deg2rad(g.getfloat("Tilt"))
    b = a.bin
    if not (np.isclose(ct.getfloat("RotationSector"),360) and n >= 3 and
            w > 0 and h > 0 and w%b == h%b == 0 and min(px, py, fr) > 0 and
            0 < sod < sdd and 0 < tilt < np.pi/2):
        raise ValueError("仅支持每圈完整、均匀采样的斜轴平板 CL；请检查 .pca 和 bin")
    geom = Geometry(sod,sdd,tilt,px*b,py*b,w//b,h//b,n,
                    -a.cx_scale*(g.getfloat("cx")-(w-1)/2)*px,
                    (g.getfloat("cy")-(h-1)/2)*py, -a.angle_sign)
    # Count only the views specified by PCA (do not double count a 360° endpoint).
    data = np.empty((n,h//b,w//b), dtype=np.float32)
    for j in range(n):
        path = a.data/f"20250612_keyboard_{start+j:05d}.tif"
        f = imread(path).astype(np.float32)
        if f.shape != (h,w):
            raise ValueError(f"{path}: {f.shape} != {(h,w)}")
        raw = f.reshape(h//b,b,w//b,b).mean(axis=(1,3))
        data[j] = -np.log(np.maximum(raw/fr, 1e-6))
        if (j+1)%100 == 0 or j+1==n:
            print(f"Loaded {j+1}/{n}", flush=True)
    return geom, data


def coverage(g, xy, z):
    """Test all eight box corners against the physical panel at every view."""
    angle = g.phase + g.step*np.arange(g.n)
    edges = [np.array([-xy/2,xy/2]), np.array([-xy/2,xy/2]), np.array([-z/2,z/2])]
    x,y,zz = [v.ravel()[None,:] for v in np.meshgrid(*edges, indexing="ij")]
    c, s = np.cos(angle)[:,None], np.sin(angle)[:,None]
    rr, tt = x*c+y*s, -x*s+y*c
    if np.min(g.sod-rr*np.sin(g.tilt)-zz*np.cos(g.tilt)) <= 0:
        return float("-inf")
    rows, cols = pix(g, rr, tt, zz)
    return float(min(rows.min(),cols.min(),g.nv-1-rows.max(),g.nu-1-cols.max()))


def rebin_grid(g, delta):
    """Map virtual midplane grid to the physical detector, with periodic angles."""
    sin, cos = np.sin(g.tilt), np.cos(g.tilt)
    # Project the four actual detector corners to z=0. When all rays cross z=0,
    # their quadrilateral bounds all measured work-plane intersections.
    u = g.col_offset + np.array([-1,1])*(g.nu-1)*g.du/2
    v = g.row_up_offset + np.array([-1,1])*(g.nv-1)*g.dv/2
    den = g.sdd*cos - v*sin
    if np.any(den <= 0):
        raise ValueError("部分探测器射线无法向前穿过 z=0，本实现不支持")
    scale = g.H/den
    rr = g.R + scale*(-g.sdd*sin-v*cos)
    lim = np.max(np.hypot(rr[:,None],scale[:,None]*u[None,:]))
    ns = int(np.ceil(lim/delta))
    nt = min(ns, int(np.floor(np.nextafter(g.R,0.)/delta)))
    if ns < 1 or nt < 1 or (2*ns+1)*(2*nt+1) > 3_000_000:
        raise ValueError("虚拟探测器网格尺寸异常：检查倾角、偏移或增大 --virtual-step-mm")
    sigma_axis = delta*np.arange(-ns,ns+1,dtype=np.float64)
    s_axis = delta*np.arange(-nt,nt+1,dtype=np.float64)
    sigma,s = np.meshgrid(sigma_axis,s_axis,indexing="ij")
    # Source tangent coordinate matches the virtual ray's s coordinate.
    shift = np.arcsin(s/g.R)
    co,si = np.cos(shift),np.sin(shift)
    row,col = pix(g, sigma*co+s*si, -sigma*si+s*co, 0)
    slope = g.sod/np.hypot(g.H,np.sqrt(g.R**2-s**2)-sigma)
    assert np.all(np.isfinite(slope))
    return sigma_axis,s_axis,row,col,shift/g.step,slope


def refdk(g, data, xyz, delta, quiet=False):
    """Per-view trilinear rebin, slope correction, ramp in s, weighted BP."""
    if data.shape != (g.n,g.nv,g.nu):
        raise ValueError(f"投影 shape={data.shape} 与几何不一致")
    sig, ss, rows, cols, ang_shift, slope = rebin_grid(g,delta)
    good = (rows>=0)&(rows<=g.nv-1)&(cols>=0)&(cols<=g.nu-1)
    # 'grid-wrap' is safe on angles; detector coordinates are separately masked.
    coords = np.empty((3,*rows.shape),dtype=np.float64)
    coords[1] = rows
    coords[2] = cols
    next_len = fft.next_fast_len(2*len(ss))
    ramp = fft.rfftfreq(next_len,delta).astype(np.float32)
    x,y,z = xyz
    xb = x[None,None,:]
    yb = y[None,:,None]
    zz = z[:,None,None]
    shape = (len(z),len(y),len(x))
    result = np.zeros(shape,dtype=np.float32)
    total_oob = 0
    for j in range(g.n):
        coords[0] = (j+ang_shift)%g.n
        plane = ndimage.map_coordinates(data,coords,order=1,mode="grid-wrap",prefilter=False)
        plane[~good] = 0  # no extrapolated measurements
        plane *= slope
        filtered = fft.irfft(fft.rfft(plane,n=next_len,axis=-1)*ramp,
                             n=next_len,axis=-1)[...,:len(ss)]
        phi = g.phase + j*g.step
        c,s = np.cos(phi),np.sin(phi)
        r = xb*c+yb*s
        t = -xb*s+yb*c
        if np.max(np.abs(t))>=g.R or np.max(z)>=g.H:
            raise ValueError("重建范围越过虚拟射线几何定义域")
        src = np.sqrt(g.R**2-t**2)
        # Eq. 23 geometry: ray through voxel, intersected with z=0.
        v_sig = (g.H*r-zz*src)/(g.H-zz)
        si = (v_sig-sig[0])/delta
        ti = np.broadcast_to((t-ss[0])/delta,shape)
        # Check actual physical measurements supporting these BP samples.
        offset = np.arcsin(t/g.R)
        row,col = pix(g, r*np.cos(offset)+t*np.sin(offset),
                         -r*np.sin(offset)+t*np.cos(offset),zz)
        invalid = ((row<0)|(row>g.nv-1)|(col<0)|(col>g.nu-1)|
                   (si<0)|(si>len(sig)-1)|(ti<0)|(ti>len(ss)-1))
        total_oob += np.count_nonzero(invalid)
        values = ndimage.map_coordinates(filtered,[si,ti],order=1,
                                          mode="constant",cval=0,prefilter=False)
        # Eq. 28 evaluated at the real source for this rebinned ray.
        proj_r = r*np.cos(offset)+t*np.sin(offset)
        cm = g.sod/(g.sod-np.sin(g.tilt)*proj_r-np.cos(g.tilt)*zz)
        result += values*(cm**2)
        if not quiet and ((j+1)%100==0 or j+1==g.n):
            print(f"Re-FDK {j+1}/{g.n}",flush=True)
    result *= np.sin(g.tilt)*abs(g.step)/2
    return result, total_oob/(g.n*result.size)


def mask_v0(shape, voxel, g, radius, thickness):
    """Circular-ROI reduction of the outer envelope in Ji §2.2, eq. (16)."""
    if not (0<radius<g.R and thickness>0):
        raise ValueError("ROI radius must lie inside source orbit; thickness must be positive")
    kz,ky,kx = (fft.fftfreq(shape[0],voxel)[:,None,None],
                fft.fftfreq(shape[1],voxel)[None,:,None],
                fft.rfftfreq(shape[2],voxel)[None,None,:])
    mask = (g.H+thickness/2)*np.abs(kz) <= (g.R-radius)*np.hypot(ky,kx)
    mask[0,0,0]=True
    return mask


def l0_xy(volume, k, qmax=1e5, kappa=5.0, repeats=2):
    """Xu et al. half-quadratic L0 gradient smoothing independently in XY."""
    def dx(x):
        return np.roll(x,-1,axis=-1)-x
    def dy(x):
        return np.roll(x,-1,axis=-2)-x
    base = fft.rfft2(volume, axes=(-2,-1))
    lap = (4*np.sin(np.pi*fft.fftfreq(volume.shape[-2]))[:,None]**2 +
           4*np.sin(np.pi*fft.rfftfreq(volume.shape[-1]))[None,:]**2).astype(np.float32)
    x=volume.copy()
    for _ in range(repeats):
        q=2*k
        while q<qmax:
            gx,gy = dx(x),dy(x)
            kill=(gx*gx+gy*gy)<k/q
            gx[kill] = gy[kill] = 0
            div=(np.roll(gx,1,axis=-1)-gx)+(np.roll(gy,1,axis=-2)-gy)
            x=fft.irfft2((base+q*fft.rfft2(div))/(1+q*lap),
                         s=volume.shape[-2:],axes=(-2,-1))
            q*=kappa
    return x


def global_tv(image, weight, steps=40):
    """3D isotropic TV proximal step, reflective differences, PDHG."""
    def gradient(a):
        b=np.zeros((3,*a.shape),dtype=a.dtype)
        b[0,:-1]=a[1:]-a[:-1]
        b[1,:,:-1]=a[:,1:]-a[:,:-1]
        b[2,:,:,:-1]=a[:,:,1:]-a[:,:,:-1]
        return b
    def adjoint(p):
        a=np.zeros_like(image)
        a[:-1]-=p[0,:-1]; a[1:]+=p[0,:-1]
        a[:,:-1]-=p[1,:,:-1]; a[:,1:]+=p[1,:,:-1]
        a[:,:,:-1]-=p[2,:,:,:-1]; a[:,:,1:]+=p[2,:,:,:-1]
        return a
    tau=sigma=0.25  # tau*sigma*||D||^2 < 1
    x=image.copy()
    extrap=x
    p=np.zeros((3,*x.shape),dtype=x.dtype)
    for _ in range(steps):
        p += sigma*gradient(extrap)
        p /= np.maximum(1,np.linalg.norm(p,axis=0)/weight)
        xp=(x-tau*adjoint(p)+tau*image)/(1+tau)
        extrap=2*xp-x
        x=xp
    return x


def fourier_l0(ref, mask, k=0.02, max_iter=500, tolerance=0.005,
               repeats=2, kappa=5.0, tv_weight=0.0, quiet=False):
    f=ref.copy()
    known=fft.rfftn(ref)[mask].copy()
    history=[]
    count=0
    tiny=np.finfo(np.float32).tiny
    for i in range(max_iter):
        z=l0_xy(f,k,kappa=kappa,repeats=repeats)
        spectrum=fft.rfftn(z)
        spectrum[mask]=known
        updated=fft.irfftn(spectrum,s=f.shape,axes=(0,1,2))
        change=float(np.abs(updated-f).sum(dtype=np.float64)/
                     max(np.abs(f).sum(dtype=np.float64),tiny))
        history.append(change)
        if not quiet:
            print(f"Fourier-L0 {i+1}: change {100*change:.3f}%",flush=True)
        f=updated
        count=count+1 if change<tolerance else 0
        if count>=3:
            break
    # Keep constrained result separate: final TV can alter its fixed spectrum.
    return f, global_tv(f,tv_weight) if tv_weight>0 else None, history


def samples(length, voxel):
    # Odd centered grid with cells contained in, not extending past, the box.
    n=int(np.floor(length/voxel+1e-9))
    if n%2==0:
        n-=1
    if n<3:
        raise ValueError("重建网格每轴至少需要 3 个体素")
    return voxel*np.arange(-(n//2),n//2+1,dtype=np.float64)


def preview(path, voxel, items, xy_index):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2,len(items),figsize=(4*len(items),6),squeeze=False,
                            layout="constrained")
    xy_z = (xy_index - (items[0][1].shape[0] - 1) / 2) * voxel
    for row in range(2):
        images = [v[xy_index] if row == 0 else v[:,v.shape[1]//2] for _, v in items]
        low, high = np.percentile(np.stack(images), [1, 99.5])
        section = f"XY, z = {xy_z:+.2f} mm" if row == 0 else "XZ, y = 0.00 mm"
        for ax,img,(label,_) in zip(axes[row],images,items):
            h,w=img.shape
            ax.imshow(img,cmap="gray",origin="lower",extent=(-w*voxel/2,w*voxel/2,
                      -h*voxel/2,h*voxel/2),vmin=low,vmax=high)
            ax.set_title(f"{label} | {section}")
            ax.set_xlabel("x (mm)")
            ax.set_ylabel("y (mm)" if row==0 else "z (mm)")
    fig.savefig(path,dpi=140)
    plt.close(fig)


def baseline_roi(path, g, xy, z):
    old=np.load(path,mmap_mode="r")
    voxel=g.du*g.sod/g.sdd
    expected=(int(np.ceil(12./voxel)),)+(int(np.ceil(50./voxel)),)*2
    if old.shape!=expected:
        raise ValueError(f"基线必须来自相同 bin 和原基线网格：{old.shape} != {expected}")
    slices=[q/voxel+(n-1)/2 for q,n in zip((z,xy,xy),old.shape)]
    if any(q.min()<0 or q.max()>n-1 for q,n in zip(slices,old.shape)):
        raise ValueError("比较 ROI 超出基线重建网格")
    return ndimage.map_coordinates(old,np.meshgrid(*slices,indexing="ij"),
                                   order=1,mode="nearest",prefilter=False)


def cli():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path,help="新建输出目录")
    p.add_argument("--bin",choices=(2,4),type=int,default=4)
    p.add_argument("--angle-sign",choices=(-1,1),type=int,default=-1)
    p.add_argument("--cx-scale",choices=(-1,0,1),type=int,default=-1)
    p.add_argument("--roi-mm",type=float,default=10.0,help="中心重建方框边长")
    p.add_argument("--depth-mm",type=float,default=6.0,help="重建深度")
    p.add_argument("--plate-mm",type=float,default=3.5,help="掩膜使用的名义板厚")
    p.add_argument("--voxel-mm",type=float,default=None,help="默认物方 bin 后像素间距")
    p.add_argument("--virtual-step-mm",type=float,default=None)
    p.add_argument("--k",type=float,default=0.02,help="直接用于重建灰度的 L0 参数；请扫参")
    p.add_argument("--iterations",type=int,default=500)
    p.add_argument("--repeats",type=int,default=2)
    p.add_argument("--kappa",type=float,default=5.)
    p.add_argument("--tv-weight",type=float,default=0.,help="可选末尾全局TV，权重需针对数据调试")
    p.add_argument("--preview",action="store_true",help="生成同窗宽窗位的 XY/XZ 图")
    p.add_argument("--xy-z-mm", type=float, default=0.0, help="XY 预览切层的 z 坐标，单位 mm")
    p.add_argument("--baseline-volume",type=Path,help="可选：比较原基线同 bin 的体积")
    p.add_argument("--baseline-label", default="Baseline ROI", help="对比图中的基线方法名称")
    p.add_argument("--refdk-only",action="store_true")
    p.add_argument("--compare-sart", action="store_true", help="追加同网格的 CPU SART-L0 对照")
    p.add_argument("--sart-relaxation", type=float, default=0.2)
    p.add_argument("--sart-exterior", type=Path, help="可选，同网格 CGLS 体积用于估计 ROI 外贡献")
    p.add_argument("--allow-incomplete",action="store_true",help="仅供实验：允许ROI存在面板漏覆盖")
    a=p.parse_args()
    choices=[a.roi_mm,a.depth_mm,a.plate_mm,a.k]
    choices += [v for v in (a.voxel_mm,a.virtual_step_mm) if v is not None]
    if (not all(np.isfinite(v) and v>0 for v in choices) or
        not np.isfinite(a.kappa) or a.kappa<=1 or a.iterations<1 or a.repeats<1 or
        not np.isfinite(a.tv_weight) or a.tv_weight<0 or a.k>=5e4 or a.plate_mm>a.depth_mm):
        p.error("输入参数无效；重建深度应涵盖板厚")
    if not np.isfinite(a.xy_z_mm):
        p.error("--xy-z-mm 必须是有限数值")
    if a.compare_sart and (a.refdk_only or not 0 < a.sart_relaxation <= 1 or a.tv_weight):
        p.error("SART-L0 对照要求 0 < 松弛因子 <= 1，且不使用末尾 TV 或 --refdk-only")
    if a.sart_exterior and not a.compare_sart:
        p.error("--sart-exterior 需要 --compare-sart")
    return a


def main():
    a=cli()
    if a.out.exists():
        raise FileExistsError(a.out)
    start = perf_counter()
    g,data=read_keyboard(a)
    load_seconds = perf_counter() - start
    margin=coverage(g,a.roi_mm,a.depth_mm)
    print(f"All-view physical ROI margin: {margin:.3f} binned pixels",flush=True)
    if margin<1 and not a.allow_incomplete:
        raise ValueError("ROI 视角覆盖不足（余量 < 1 像素）；缩小 --roi-mm 或检查几何")
    voxel=g.du*g.sod/g.sdd if a.voxel_mm is None else a.voxel_mm
    delta=voxel if a.virtual_step_mm is None else a.virtual_step_mm
    xy,z=samples(a.roi_mm,voxel),samples(a.depth_mm,voxel)
    xy_index = int(np.argmin(np.abs(z - a.xy_z_mm)))
    if abs(z[xy_index] - a.xy_z_mm) > voxel / 2:
        raise ValueError("--xy-z-mm 超出重建体的 z 范围")
    a.out.mkdir(parents=True,exist_ok=False)
    start = perf_counter()
    ref,miss=refdk(g,data,(xy,xy,z),delta)
    refdk_seconds = perf_counter() - start
    if not a.compare_sart:
        del data
    np.save(a.out/"refdk.npy",ref)
    rec={"geometry":asdict(g),"shape_zyx":list(ref.shape),"voxel_mm":voxel,
         "virtual_step_mm":delta,"roi_box_mm":a.roi_mm,"roi_depth_mm":a.depth_mm,
         "plate_thickness_mm":a.plate_mm,"k":a.k,"roi_panel_margin_pixels":margin if np.isfinite(margin) else None,
         "rebinned_sample_oob_fraction":miss}
    if a.preview:
        rec["preview_xy_z_mm"] = float(z[xy_index])
    rec["timing_seconds"] = {"load": load_seconds, "refdk": refdk_seconds}
    def save_meta():
        (a.out/"run.json").write_text(json.dumps(rec,indent=2,allow_nan=False),encoding="utf-8")
    save_meta()
    print(f"Re-FDK: rebinned samples outside measured support {100*miss:.4f}%",flush=True)
    if miss>0 and not a.allow_incomplete:
        raise ValueError("虚拟重采样的覆盖不足：保留 Re-FDK 诊断，未运行 Fourier-L0")
    items=[("Re-FDK",ref)]
    baseline = []
    if a.baseline_volume:
        base=baseline_roi(a.baseline_volume,g,xy,z)
        np.save(a.out/"baseline_roi.npy",base)
        baseline.append((a.baseline_label, base))
    if a.refdk_only:
        if a.preview:
            preview(a.out/"comparison.png",voxel,items + baseline,xy_index)
        return
    # The disk circumscribes the square ROI used by the calculation.
    start = perf_counter()
    mask=mask_v0(ref.shape,voxel,g,a.roi_mm/np.sqrt(2),a.plate_mm)
    rec["timing_seconds"]["fourier_mask"] = perf_counter() - start
    np.save(a.out/"v0_rfft.npy",mask)
    start = perf_counter()
    vol,tv,history=fourier_l0(ref,mask,a.k,a.iterations,repeats=a.repeats,
                              kappa=a.kappa,tv_weight=a.tv_weight)
    rec["timing_seconds"]["fourier_iteration_total"] = perf_counter() - start
    np.save(a.out/"fourier_l0.npy",vol)
    if tv is not None:
        np.save(a.out/"fourier_l0_tv.npy",tv)
    rec.update(v0_rfft_fraction=float(mask.mean()),relative_l1_changes=history,
               tv_weight=a.tv_weight)
    save_meta()
    items.append((f"Fourier-L0 ({len(history)} iterations)",vol))
    if tv is not None:
        items.append(("Final TV",tv))
    if a.compare_sart:
        from sart_l0 import exterior_volume, prepare_sart, sart_l0

        start = perf_counter()
        outside = exterior_volume(a.sart_exterior, g, ref.shape, voxel) if a.sart_exterior else None
        views = prepare_sart(g, data, ref.shape, voxel, outside)
        rec["timing_seconds"]["sart_setup"] = perf_counter() - start
        del data, outside
        sart, sart_history, round_times = sart_l0(ref, views, a.k, a.iterations,
                                                   a.repeats, a.kappa, a.sart_relaxation)
        np.save(a.out/"sart_l0.npy", sart)
        rec["timing_seconds"]["sart_rounds"] = round_times
        rec["sart"] = {"relaxation": a.sart_relaxation, "exterior": str(a.sart_exterior) if a.sart_exterior else None,
                       "relative_l1_changes": sart_history, "voxel_update": "one update per projection per sweep"}
        save_meta()
        items.append((f"SART-L0 ({len(sart_history)} sweeps)", sart))
    if a.preview:
        preview(a.out/"comparison.png",voxel,items + baseline,xy_index)


if __name__=="__main__":
    main()
