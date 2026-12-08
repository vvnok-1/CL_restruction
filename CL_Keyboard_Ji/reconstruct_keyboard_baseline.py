"""LUT Keyboard CL baseline: CIL + ASTRA (GPU)."""
import argparse
import configparser
from pathlib import Path


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--method", choices=("cgls", "fista-tv"), default="cgls")
    p.add_argument("--bin", type=int, choices=(2, 4), default=4)
    p.add_argument("--iterations", type=int)
    p.add_argument("--angle-sign", type=int, choices=(-1, 1), default=-1)
    p.add_argument("--cx-scale", type=int, choices=(-1, 0, 1), default=-1)
    p.add_argument("--pad", type=int, default=0)
    p.add_argument("--pad-weight", type=float, default=0.05)
    p.add_argument("--initial", type=Path)
    p.add_argument("--tv-rel", type=float, default=0.0025)
    p.add_argument("--xy-z", type=int, default=63)
    a = p.parse_args()
    if a.iterations is None:
        a.iterations = 30 if a.method == "cgls" else 20
    if a.iterations < 1 or a.pad < 0 or not 0 <= a.pad_weight <= 1:
        p.error("invalid iterations, pad or pad-weight")
    if a.method == "fista-tv" and (a.initial is None or not 0 < a.tv_rel < float("inf")):
        p.error("fista-tv requires --initial and a positive finite --tv-rel")
    return a


def load_data(a):
    import numpy as np
    import tifffile
    from cil.framework import AcquisitionGeometry, ImageGeometry

    pca = list(a.data.glob("*.pca"))
    if len(pca) != 1:
        raise ValueError("Expected exactly one .pca file")
    m = configparser.ConfigParser()
    with pca[0].open(encoding="utf-8-sig") as f:
        m.read_file(f)
    g, ct, im, det = (m[x] for x in ("Geometry", "CT", "Image", "Detector"))
    sod, sdd = g.getfloat("FOD"), g.getfloat("FDD")
    ad = sdd - sod
    t = np.deg2rad(g.getfloat("Tilt"))
    s, c = np.sin(t), np.cos(t)
    n, first = ct.getint("NumberImages"), ct.getint("StartImg")
    sector = ct.getfloat("RotationSector")
    w, h, free = im.getint("DimX"), im.getint("DimY"), im.getfloat("FreeRay")
    px, py = det.getfloat("PixelsizeX"), det.getfloat("PixelsizeY")
    b = a.bin
    if not (0 < sod < sdd and free > 0 and px > 0 and py > 0 and n > 0):
        raise ValueError("Invalid geometry/intensity metadata")
    if w % b or h % b:
        raise ValueError("Detector dimensions must be divisible by bin")
    paths = [a.data / f"20250612_keyboard_{i:05d}.tif" for i in range(first, first+n)]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)

    ag = AcquisitionGeometry.create_Cone3D(
        source_position=[0, -sod*s, sod*c],
        detector_position=[0, ad*s, -ad*c],
        detector_direction_x=[1, 0, 0],
        detector_direction_y=[0, c, s],
        rotation_axis_position=[0, 0, 0],
        rotation_axis_direction=[0, 0, 1],
    )
    ag.set_angles(a.angle_sign*np.linspace(0, sector, n, endpoint=False, dtype=np.float32),
                  angle_unit="degree")
    ag.set_panel((w//b, h//b), (px*b, py*b), origin="top-left")
    ag.set_labels(["angle", "vertical", "horizontal"])
    u = (g.getfloat("cx") - (w-1)/2)*px
    v = (g.getfloat("cy") - (h-1)/2)*py
    d = ag.config.system.detector
    d.position = d.position - a.cx_scale*u*d.direction_x + v*d.direction_y
    print(f"Detector offsets: u={u:.6f} mm, v={v:.6f} mm, cx-scale={a.cx_scale}", flush=True)
    data = ag.allocate(0)
    values = data.as_array()
    for i, path in enumerate(paths):
        image = tifffile.imread(path).astype(np.float32)
        if image.shape != (h, w):
            raise ValueError(f"{path.name}: actual {image.shape}; expected {(h,w)}")
        intensity = image.reshape(h//b, b, w//b, b).mean(axis=(1, 3))
        values[i] = -np.log(np.maximum(intensity/free, 1e-6))
        if (i+1) % 100 == 0 or i+1 == n:
            print(f"Loaded {i+1}/{n}", flush=True)
    del values
    data.reorder("astra")
    voxel = px*b/(sdd/sod)
    nx = ny = int(np.ceil(50.0/voxel))
    nz = int(np.ceil(12.0/voxel))
    ig = ImageGeometry(voxel_num_x=nx, voxel_num_y=ny, voxel_num_z=nz,
                       voxel_size_x=voxel, voxel_size_y=voxel, voxel_size_z=voxel)
    return data, ig, voxel


def extend(data, pad, weight):
    import numpy as np

    if tuple(data.dimension_labels) != ("vertical", "angle", "horizontal"):
        raise ValueError("Expected ASTRA ordering (vertical, angle, horizontal)")
    measured = data.as_array()
    nv, na, nu = measured.shape
    ag = data.geometry.copy()
    ag.set_panel((nu+2*pad, nv+2*pad), (ag.pixel_size_h, ag.pixel_size_v),
                 origin=ag.config.panel.origin)
    ext = ag.allocate(None, dtype=np.float32)
    target = ext.as_array()
    tail = 0.5*(1.0 + np.cos(np.pi*np.arange(1, pad+1, dtype=np.float32)/pad))
    ramp_v = np.concatenate((tail[::-1], np.ones(nv, np.float32), tail))
    ramp_u = np.concatenate((tail[::-1], np.ones(nu, np.float32), tail))
    blend = ramp_v[:, None]*ramp_u[None, :]
    inner = slice(pad, -pad)
    for i in range(na):
        frame = measured[:, i, :]
        bg = np.percentile(frame[::4, ::4], 5)
        target[:, i, :] = bg + (np.pad(frame, pad, mode="edge")-bg)*blend
        target[inner, i, inner] = frame
    sw = np.full((nv+2*pad, 1, nu+2*pad), np.sqrt(weight), dtype=np.float32)
    sw[inner, :, inner] = 1.0
    return ext, sw


def main():
    a = arguments()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from cil.optimisation.algorithms import CGLS, FISTA
    from cil.optimisation.operators import LinearOperator
    from cil.plugins.astra import ProjectionOperator

    class ZeroStartCGLS(CGLS):
        def set_up(self, initial, operator, data):
            self.x, self.operator = initial, operator
            self.r = data.copy()
            self.s = operator.adjoint(self.r)
            self.p = self.s.copy()
            self.q = operator.range_geometry().allocate(0)
            self.norms0 = self.norms = self.s.norm()
            self.gamma = self.norms0**2
            self.configured = True

    class WeightedProjection(LinearOperator):
        def __init__(self, projector, sw):
            super().__init__(projector.domain_geometry(),
                             range_geometry=projector.range_geometry())
            self.projector, self.sw = projector, sw

        def direct(self, x, out=None):
            y = self.range_geometry().allocate(None) if out is None else out
            self.projector.direct(x, out=y)
            np.multiply(y.as_array(), self.sw, out=y.as_array())
            if out is None:
                return y

        def adjoint(self, y, out=None):
            tmp = self.range_geometry().allocate(None)
            np.multiply(y.as_array(), self.sw, out=tmp.as_array())
            return self.projector.adjoint(tmp, out=out)

    a.out.mkdir(parents=True, exist_ok=False)
    data, ig, voxel = load_data(a)
    if a.pad:
        data, sw = extend(data, a.pad, a.pad_weight)
    op = ProjectionOperator(image_geometry=ig, acquisition_geometry=data.geometry, device="gpu")
    if a.pad:
        op = WeightedProjection(op, sw)
        np.multiply(data.as_array(), sw, out=data.as_array())
    print(f"Projection {data.shape}; volume {ig.shape}; voxel {voxel:.6f} mm", flush=True)
    nz, ny, nx = ig.shape
    if a.method == "cgls":
        solver = ZeroStartCGLS(initial=ig.allocate(0), operator=op, data=data,
                               update_objective_interval=10)
    else:
        from cil.optimisation.functions import LeastSquares, TotalVariation
        reference = np.load(a.initial, mmap_mode="r")
        if reference.shape != ig.shape or not 0 <= a.xy_z < nz:
            raise ValueError("Initial-volume shape or XY slice does not match reconstruction")
        initial = ig.allocate(None)
        np.maximum(reference, 0.0, out=initial.as_array())
        loss = LeastSquares(A=op, b=data, c=0.5)
        bp = op.adjoint(data)
        scale = float(np.percentile(np.abs(bp.as_array()[::3, ::3, ::3]), 95))
        del bp
        alpha, lip = a.tv_rel*voxel*scale, float(loss.L)
        if not (np.isfinite(alpha) and alpha > 0 and np.isfinite(lip) and lip > 0):
            raise ValueError(f"Invalid alpha={alpha} or L={lip}")
        print(f"TV alpha={alpha:.6g}; FISTA step={0.9/lip:.6g}", flush=True)
        solver = FISTA(initial=initial, f=loss,
                       g=alpha*TotalVariation(max_iteration=10, lower=0.0),
                       step_size=0.9/lip, update_objective_interval=10)

    def draw(ax, img, title, low, high):
        ax.imshow(img, cmap="gray", origin="lower", vmin=low, vmax=high)
        ax.set_title(title)

    for start in range(0, a.iterations, 10):
        count = min(10, a.iterations-start)
        solver.run(count)
        completed = start+count
        volume = solver.solution.as_array()
        np.save(a.out / f"volume_iter_{completed:03d}.npy", volume)
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        for ax, img, name in zip(axes, (volume[nz//2], volume[:, ny//2], volume[:, :, nx//2]),
                                  ("XY", "XZ", "YZ")):
            draw(ax, img, f"{name}, iteration {completed}", *np.percentile(img, [1, 99]))
        fig.tight_layout()
        fig.savefig(a.out / f"slices_iter_{completed:03d}.png", dpi=150)
        plt.close(fig)
        print(f"Saved iteration {completed}", flush=True)

    if a.method == "fista-tv":
        z, y = a.xy_z, ny//2
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
        for row, before, after, name in (
            (axes[0], reference[z], volume[z], f"XY z={z}"),
            (axes[1], reference[:, y], volume[:, y], f"XZ y={y}"),
        ):
            low, high = np.percentile(np.stack([before, after]), [1, 99])
            draw(row[0], before, f"CGLS | {name}", low, high)
            draw(row[1], after, f"FISTA + TV | {name}", low, high)
        fig.savefig(a.out / "compare_cgls_tv.png", dpi=180)
        plt.close(fig)


if __name__ == "__main__":
    main()
