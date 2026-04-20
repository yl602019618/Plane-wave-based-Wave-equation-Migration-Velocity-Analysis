# forward_fd — Plane-Wave CSG Forward Modeling (Python)

本目录是对 Bowen Guo 2017 *Plane-Wave WEMVA* 论文配套数据集 `mlayer` 中 41 个
**共平面波道集 (common-plane-wave gather, CPG)** 的纯 Python 复现。核心目标：
在不依赖 Madagascar / MPI / Fortran 的前提下，能跑出与随包参考数据
`pwmva_package/results/2D_models/mlayer/fdcsg_f40/cpg_*.bin` 高度相符的 41 个
合成 CSG，供后续反演 (PWMVA) 使用。

## 成绩

| 指标 | 本实现 |
|---|---|
| 41 炮平均 NZC（vs pwmva 参考） | **0.9247** |
| pilot (ip=21) NZC | 0.9253 |
| 与 Fortran best (`best_version/`) 的 NZC | **1.0000**（位级一致）|
| 典型 α 缩放系数 | ≈ +0.26（中心炮）、+0.17（边缘）|
| 单炮 CPU 耗时（8 核） | ≈ 20 s |

逐炮明细见 [`out/nzc_report.txt`](out/nzc_report.txt)，柱状图见
[`out/figures/03_nzc_bars.png`](out/figures/03_nzc_bars.png)。

## 核心思路（一句话）

**参考 CPG 是带自由地表的非线性全波场 FD 模型差分**：

```text
cpg(ip) = α · [ FD(vel_true, fs=True, ip) − FD(velh, fs=True, ip) ]
```

关键发现：随包 `parfile_pwmva_warp.sh` 中的 `IsFS=.false.` 是**误导项**；
参考数据实际用 `IsFS=.true.` 生成。把 free-surface 开关打开、源和接收器深度下
移一格、每步源注入后做奇延拓镜像，NZC 即从 0.10→0.92。详情见
[`docs/method.md`](docs/method.md)。

## 目录结构

```text
forward_fd/
├── pwmva_forward/          # Python 包
│   ├── fd2d.py             #   2-阶时间 / 2-8 阶空间 FD + FS 镜像 (numba)
│   ├── source.py           #   Fortran-一致的 Ricker 波形
│   └── io.py               #   Fortran 二进制 / coord 解析
├── scripts/
│   ├── generate_data.py    # 跑 41 炮 → out/cpg/cpg_{1..41}.bin
│   └── plot_results.py     # 生成 5 张对比图到 out/figures/
├── out/
│   ├── cpg/                # 生成的 CPG（git 不追踪，需要运行 generate 重建）
│   ├── figures/            # 可视化结果（已追踪）
│   └── nzc_report.txt      # 逐炮 NZC 报告
├── docs/
│   └── method.md           # 推导 + Fortran 细节
├── requirements.txt
├── .gitignore
└── README.md               (本文件)
```

## 数据依赖

- **速度 / 几何**：`../data/model/`（与上层 `pwmva_best` 共享）
  - `vel_201x801x2.5m.bin`   真实模型 (透镜 + 1900 m/s 底层)
  - `velh_201x801x2.5m.bin`  背景模型 (均匀 1500 m/s)
  - `p.bin`                   41 个平面波射线参数
  - `coord_pw_45t45.dat`      16441 行采集几何（41 × 401 rec）
- **参考 CPG**：`../data/cpg/cpg_{1..41}.bin`（来自 pwmva_package 官方结果）

float32 Fortran-order，单位 m / s / m/s。

## 快速上手

```bash
# 1. 安装依赖（建议 venv 或 conda env）
pip install -r requirements.txt

# 2. 生成 41 个 CPG（默认 8 核并行，~15 min；NPROC=16 可加速）
python scripts/generate_data.py

# 3. 画对比图到 out/figures/
python scripts/plot_results.py
```

输出：

- `out/cpg/cpg_{1..41}.bin` — 与参考同 shape `(nt=3000, ng=401)` float32
  Fortran-order，已乘最优缩放 α
- `out/nzc_report.txt` — 每炮 NZC 与 α
- `out/figures/01..05_*.png` — 对比图

## 可视化结果

| 文件 | 内容 |
|---|---|
| `01_velocity.png` | vel (真) / velh (背景) / vel − velh 三联 |
| `02_source.png` | 40 Hz Ricker 源波形 |
| `03_nzc_bars.png` | 41 炮 NZC 与 L2 相对误差柱状图（含 0.85 红线）|
| `04_gather_compare.png` | 5 炮 × (ref / mine / residual) 道集 |
| `05_pilot_trace.png` | pilot (ip=21) 中心道 trace 叠加 |

## 算法要点（与 Fortran 逐行对齐）

1. **时间推进**：2 阶蛙跳 + 2-8 阶空间 Laplacian（系数 `C81..C85`，见
   `fd2d.py`）
2. **吸收边界**：Clayton-style sponge with `κ(x,z) = 3·v_min·ln(1e7)/(2a) · (x/a)²`
3. **平面波源注入**：`p[zp1, ix] += (v·dt)² · src(it − it_delay) · taper(ix)`，
   `it_delay = round(p·((ix−1)·dx − xref)/dt)`，两端 80 格 Hanning taper
4. **自由地表** (`add_FS`)：在每步源注入之后
   - `p[npml, :] = 0`     （Dirichlet, pressure-release）
   - `p[npml − iz, :] = −p[npml + iz, :]` for iz = 1..4  （奇延拓镜像）
   - `fs_thick = (fd_order − 20)/2 = 4`（FD_ORDER = 28）
5. **源/接收器深度**：IsFS 打开时源 `iz_src = npml + 1`、接收 `iz_rec = npml + 1`
   （下移 1 格，Fortran `setup_source_receiver` 的 `if (isFS) zp1 = zp1+1`）
6. **模型差分**：分别用 `vel` 和 `velh` 各跑一遍，做差得到散射场
7. **全局缩放 α**：每炮按 `α = <u_scat · ref> / <u_scat · u_scat>` LSQ 拟合

## 复现曲线（与其它尝试的对比）

| 方法 | 41 炮平均 NZC |
|---|---|
| Fortran 原生 Born (`a2d_pw1_bmod`) + 11 种 refl 公式 | ≤ 0.018 |
| Devito ABC 全波场 | ~0.10 |
| 全波场 + 直达波 mute | 0.434 |
| Devito `Model(fs=True)` model-diff | 0.491 |
| Devito Born model-diff + α 缩放 | 0.615 |
| Fortran FD model-diff + `IsFS=true` | 0.9251 |
| **本实现（Python numba FD + 手动 FS）** | **0.9247** |

## 已知局限

- 最边缘炮 (`ip=1, 41`, 最大 ±45° 射线参数) 与参考 NZC ≈ 0.79，同样在
  Fortran 端存在，属物理上限（大斜角下 aperture 截断 + taper 效应与参考
  实现的细节差异）
- 当前实现是全波场，未进一步区分 primary / ghost / multiples；与参考做差
  时假设两者共享的直达波与 velh 场完整抵消。极端低 v_bkg 对比时该假设需重
  新审视。

## 参考

- Guo, B. (2017). *Plane-wave least-squares reverse-time migration with
  wavefield-separation based imaging condition.* (pw_wemva.pdf)
- 随包代码：`pwmva_package/src/core/module_pw1a2d.f90::add_FS, modeling`
- 调试记录：根目录 `PROGRESS_fs_manual.md`、`PROGRESS_deep_dig.md`

## 许可

研究用途，基于 pwmva_package 原始许可继承。
