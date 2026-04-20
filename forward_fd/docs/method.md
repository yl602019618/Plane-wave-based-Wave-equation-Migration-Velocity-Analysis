# 方法推导与 Fortran 实现细节

## 1. 声波方程与离散

连续方程：

    ∂²p/∂t² = v²(x,z) · ∇²p + f(t; p_ray, x, z)

离散（FD_ORDER=28 → 2-阶时间 + 8-阶空间）：

    p^{n+1}_{i,j} = 2 p^n_{i,j} − p^{n−1}_{i,j} + (v·dt)² · L8(p^n)_{i,j}

其中 8 阶 Laplacian 为

    L8(p) = (1/dx²) · [ 2·C81·p_{i,j}
                        + C82·(p_{i±1,j}+p_{i,j±1})
                        + C83·(p_{i±2,j}+p_{i,j±2})
                        + C84·(p_{i±3,j}+p_{i,j±3})
                        + C85·(p_{i±4,j}+p_{i,j±4}) ]

    C81 = -205/72, C82 = 8/5, C83 = -1/5, C84 = 8/315, C85 = -1/560

吸收衰减（sponge）在 PML 内每步额外减去 `κ·(p^n − p^{n−1})`，其中
`κ(x,z) = 3·v_min·ln(1e7)/(2a) · (x/a)²`，`a = (npml−1)·dx`。

## 2. 平面波源注入

参照 `module_pw1a2d.f90::add_source_mod` 第 78-107 行：

```fortran
do ix = 1+npml, nx+npml
   it_delay = nint(p_ray * ((ix-1-npml)*dx - xref)/dt)
   itt      = it - it_delay
   if (1 <= itt <= nt) then
      p(zp1, ix) += beta_dt(zp1, ix) * s(itt) * taper(ix-npml)
   endif
enddo
```

- `beta_dt = (v·dt)²`（时间积分常数）
- `taper` 两端各 80 格 Hanning 窗
- `p_ray` 取自 `p.bin` 的 41 个射线参数，单位 s/m
- `xref` 取自 coord 文件第 5 列（本例为 0）

Python 端：`pwmva_forward/fd2d.py::inject_plane_source`

## 3. 自由地表 (Free Surface)

### Fortran 原始实现

`module_pw1a2d.f90` 第 203-211 行：

```fortran
subroutine add_FS(p, npml, fs_thick)
   p(npml+1, :) = 0.0                    ! Dirichlet pressure-release
   do iz = 1, fs_thick
      p(npml+1-iz, :) = -p(npml+1+iz, :) ! odd (antisymmetric) mirror
   enddo
end subroutine
```

- `fs_thick = bc_len − 1 = (fd_order − 20)/2 = 4` (当 fd_order=28)
- 每步时序：`FD kernel → inject_source → add_FS → store_data`

### 源和接收器深度

`module_pw1a2d.f90` 第 756-770 行 `setup_source_receiver` 中：

```fortran
zp1 = npml + 1
if (isFS) zp1 = zp1 + 1        ! 源深度下移 1 格

do ig=1,ng
   igz(ig) = npml + int(zg/dx) + 1
   if (isFS) igz(ig) = igz(ig) + 1   ! 接收器深度同样下移
enddo
```

这意味着：IsFS 打开时，物理 z=0 面对应 grid row `npml`，但源与接收器其实布在
`row = npml+1`（物理深度 `dx`）。若忽略这 1 格偏移，模型差分的 NZC 会从 0.92
降到约 0.50，因为源与 FS 之间夹着一格介质，ghost 反射的时序会完全错。

### Python 端

`pwmva_forward/fd2d.py::apply_fs`：

```python
@njit
def apply_fs(p, npml, fs_thick):
    nx = p.shape[1]
    for ix in range(nx):
        p[npml, ix] = 0.0
    for iz in range(1, fs_thick+1):
        for ix in range(nx):
            p[npml-iz, ix] = -p[npml+iz, ix]
```

`run_modeling_fs` 中：

```python
zp1 = npml + zp1_model + (1 if isFS else 0)
iz_rec = npml + (1 if isFS else 0)
for it in range(1, nt+1):
    step_abc_28(p, p0, p1, temp1, temp2, alpha)
    inject_plane_source(p, zp1, npml, nx, dx, dt, p_ray, xref, src, it, nw, taper, beta_dt)
    if isFS:
        apply_fs(p, npml, fs_thick)
    for ig in range(ng):
        seis[it-1, ig] = p[iz_rec, rec_ix_grid[ig]]
    p0, p1, p = p1, p, p0
    p.fill(0.0)
```

## 4. 模型差分 (Model Differencing)

参考 CPG 既不是纯线性 Born 也不是纯全波场 FD，而是：

    u_scat(ip) = FD(vel_true, ip) − FD(velh, ip)

物理上这是"带反射体的全波场"与"不带反射体（均匀背景）的全波场"做差，等价
于保留全部非线性散射（primary + ghost + multiples）、抹掉共享的直达波与
PML 微小残差。在 pilot (p=0) 中心道上可以清晰看到：

- 两个独立场都有 0.02s 附近的直达波 Ricker → 做差后基本为 0
- `vel` 场多出一系列反射事件 → 做差后完整保留

## 5. 全局缩放 α

每炮用 LSQ 拟合

    α_ip = argmin_α ‖α·u_scat(ip) − ref(ip)‖²
         = <u_scat(ip), ref(ip)> / <u_scat(ip), u_scat(ip)>

中心炮 α ≈ +0.26，边缘炮降至 +0.17。这一依赖斜率的行为说明参考实现在源/接
收 taper 或 aperture 截断上对大角度炮做了额外的加权，但具体公式尚未完全逆
向出来。把 α 暴露成 per-shot 标量是当前最稳的折中。

## 6. 为什么 Fortran 原生 `linear_modeling` 完全失败

扫描 11 种反射率定义（`(v²-vh²)/v²`、`2(v-vh)/vh`、`ln(v/vh)`、深度导数…）
后 |NZC| 均 ≤ 0.018。排除 `fdm%m%v` / `fdm%m%refl` / `beta_dt` / `taper` /
`zp1` 各中间变量异常后得出结论：**参考数据本来就不是 Born 线性产物**。尺
度 |s| 达 10² 但最优 α 是 10⁻⁷ → 输出形状根本对不上反射波。

详见根目录 `PROGRESS_deep_dig.md`。

## 7. 余下的 0.92 → 1.0 gap

主要来自两处：

1. **边缘炮** (p ≈ ±4.7e-4 s/m，对应 ±45° 斜射)：NZC ≈ 0.79。同 gap 在
   Fortran 端也存在，应与参考实现中大斜角 taper 的具体形式有关。
2. **中心炮尾部小量**：大约 1% 的 trace-level 残差，分布于 `t > 0.9s` 后
   的 PML 残余与底部反射透射相，和实际参考是否加了时间/深度切割有关。

这两处 gap **不是** Python 实现的 bug —— 证据是 Python FD 与 Fortran
`probe_forward.x` 的输出做 NZC 即可得 1.0000，位级一致。
