# CL_Keyboard：Ji 等双域方法的 CPU 参考实现

代码包可以整体放进 `CL_Keyboard`。不覆盖之前的 CGLS / FISTA+TV，也不修改原始数据。数据输入继续使用原实验的 `.pca` 与 TIFF，默认 `bin 4 / angle-sign -1 / cx-scale -1`，按 `.pca` 的 NumberImages 取帧，不加入重复的 360° 末帧。沿用原基线先对强度分箱再用 FreeRay 取负对数的处理；未新增平暗场校正或绝对灰度标定。

## 先跑一次小 ROI

在服务器上解压后执行。论文版仅需 NumPy、SciPy，以及 tifffile（或 Pillow）；出图还需 Matplotlib，不依赖 CIL、ASTRA 或 GPU。

```bash
conda activate lut_cl
DATA=/root/CL_Dataset/LUT_keyboard

# 先检查几何和 Re-FDK。使用一个尚不存在的输出目录。
python -u reconstruct_ji.py --data "$DATA" --out out_refdk \
  --roi-mm 10 --depth-mm 6 --plate-mm 3.5 --refdk-only --preview

# 确认 Re-FDK 切片方向后，在同一 ROI 跑双域迭代。20 轮是试跑上限。
python -u reconstruct_ji.py --data "$DATA" --out out_fourier_l0 \
  --roi-mm 10 --depth-mm 6 --plate-mm 3.5 --iterations 20 --preview
```

- `--baseline-volume /path/to/volume_iter_030.npy` 可将相同 bin、原始中心网格和几何下的 CGLS 或 FISTA+TV 体积重采样到同一 ROI，随 `--preview` 一起生成同灰度窗对照图。命令行只能核对形状，输入的几何和角度设置要与本次一致。
- `--preview --xy-z-mm 1.15` 将上排 XY 图切到最接近 z = +1.15 mm 的体素层，实际层位记在 `run.json` 的 `preview_xy_z_mm`。例如，传入 CGLS 体积并加 `--baseline-label "CGLS (30 iterations)"`，会按 Re-FDK、Fourier-L₀、CGLS 的顺序出图。下排仍切在 y = 0 mm。
- 修改 `--k` 时使用不同输出目录。0.02 是论文实验起点，不是已为 Keyboard 标定的数值。默认迭代上限 500；连续 3 轮相对 L1 变化小于 0.5% 即停。
- 若想比较论文所述的末尾全局 TV，可另跑并指定 `--tv-weight` 的正值。正文未给出可直接迁移的终处理权重，默认关闭。终处理另存，不会替换频域约束后的结果。

## 文件和检查

| 输出 | 含义 |
|---|---|
| `refdk.npy` | Re-FDK 初值，轴顺序 Z,Y,X |
| `v0_rfft.npy` | 可信频域布尔掩膜，未 fftshift，X 为半谱 |
| `fourier_l0.npy` | 每轮保留 V0 频率的双域结果 |
| `fourier_l0_tv.npy` | 可选的最终全局 TV 结果，可能改变 V0 内的频率 |
| `comparison.png` | 可选，统一灰度窗的中心 XY 和 XZ 切片 |
| `run.json` | 几何、ROI 覆盖余量、越界比例和收敛记录 |

计算前检查 ROI 边界在全部物理视角的覆盖，后查重采样后的反投影点；覆盖不足默认不继续做 Fourier-L₀，先缩小 `--roi-mm` 或核对几何。**ROI 全角度覆盖不等于整板投影完整。** 对键盘原始截断帧，面板外射线在滤波前置零，不视为额外测量；结果仍可能包含截断伪影。圆形支持模型也只适用于中心局部窗口的近似，不证明掩膜里的每一项频率都无误。请先看走线、孔洞与层间重影，不建议直接做灰度定量。

## 公式对应与实现选择

参考 Ji 等，DOI `10.1016/j.optlaseng.2025.109590`，第 2 节、算法 1–3 和附录 B。

- **Re-FDK：** 按图 6 和公式 (20)–(25) 的共线关系，用正交的水平径向/切向坐标构造中平面虚拟探测器。用切向坐标决定源角修正，交实际带偏移的探测器后，做角度周期的三线性插值。公式 (20) 的符号与后文图示、公式 (27) 的横纵用法不完全一致，所以这里使用显式射线交点，不逐字照抄两个符号。应用 (27) 的斜率权重、附录 B 的切向 ramp，以及 (28)–(29) 的距离平方权重。距离使用产生该虚拟样本的实际源角。以 Re-FDK 作为迭代初值，这是一项明确实现选择。
- **V0：** 对 (16) 的外包络取中心圆形 ROI 的特例。对绕轴的圆，代码把满足 `(H + plate_thickness/2) * |kz| <= (R - radius) * hypot(kx, ky)` 的区域作为 V0，H、R 为源高和轨迹半径。代码用方形 ROI 的外接圆给出保守半径。保留 DC；不把部分覆盖区域设为固定频率。
- **Fourier-L₀：** 对 XY 切片做 Xu 型 L₀ 梯度正则化；三维 FFT 后只覆盖 V0，再做逆变换。全局 TV 是独立的最后步骤，不等同于基线的 FISTA+TV。

## SART-L₀ 对照

CPU 对照另外需要 `numba`。在原重建命令上加 `--compare-sart`，两种方法会使用同一个 Re-FDK 初值和相同的逐层 L₀ 设置。SART 每个角度完成一次带行、列归一化的更新，扫完所有视角后做一次 L₀。默认松弛因子为 0.2，可通过 `--sart-relaxation` 指定。

在截断键盘数据上，可加 `--sart-exterior /path/to/cgls_volume.npy`。该体积须来自相同 bin、几何和中心网格。程序将其中 ROI 置零，只用其外部体素估计穿过 ROI 射线的外围投影贡献。此条件对照依赖已有 CGLS 结果，不能当成从零开始重建整板的基准。

`sart_l0.npy` 保存重建体。`run.json` 分别记录读取、公共 Re-FDK、Fourier 掩膜及迭代、SART 投影器准备及每轮用时。投影器准备含首次 JIT 编译及可选的外围投影，生成已有 CGLS 体积的时间需另计。加 `--preview --xy-z-mm 1.15` 可看同窗 XY/XZ 对比。稀疏投影矩阵按角度缓存，大 ROI 的内存占用随射线数增加。

## 验证

`python -m unittest -v test_synthetic` 检查解析球体锥束投影、偏移和角度反向、频谱回填与早停、PCA/TIFF 到 NPY/PNG 的命令行流程，以及 SART 射线长度、外围贡献和投影残差。CGLS / FISTA+TV 使用 `reconstruct_keyboard_baseline.py`（需要 CIL/ASTRA）。
