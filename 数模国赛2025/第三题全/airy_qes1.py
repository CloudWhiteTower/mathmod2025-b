# -*- coding: utf-8 -*-
"""
Airy 全谱拟合（掩蔽 800–1100 cm^-1 强吸收带）
- 读入：Excel/CSV，第一列=波数(cm^-1)，第二列=反射率(%, 或 0-1)
- 模型：多光束干涉 Airy 反射率 + (幅度缩放a + 基线b)
- 折射率：常数 n 或 外部表格(波数/波长)样条插值
- 结果：拟合厚度 d(μm)、等效反射率 R、a、b；绘制拟合与残差

依赖：numpy, pandas, scipy, matplotlib
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
from scipy.optimize import least_squares
import os

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ===================== 用户区：基础配置 =====================
FILE_PATH = r"C:\Users\Cloud\Desktop\数模国赛2025\B题\附件\附件1.xlsx"  # 支持 .xlsx/.csv；两列：波数(cm^-1)、反射率
HAS_HEADER = True              # 若文件首行是表头就 True；否则 False

# 折射率来源: "const" 或 "table"
N_SOURCE = "const"             # "const" / "table"
N_CONST  = 2.65                # SiC 在中红外的近似常数，保持原始值
N_TABLE_PATH = r"C:\Users\Cloud\Desktop\test1\工作簿forairy.xlsx"  # 当 N_SOURCE="table" 时启用

# 入射角(度)
ALPHA_DEG = 10.0  # 恢复原始入射角

# 使用的波数范围（拟合区间）
NUMIN, NUMAX = 400.0, 4000.0

# 强吸收带掩码区间（排除区）
MASK_BANDS = [(800.0, 1100.0)]

# 非线性拟合的初值与边界
INIT = dict(d_um=8.0, R=0.30, a=1.0,  b=0.0)         # 初值 - 调整初始厚度到合理范围
BOUNDS = dict(d_um=(3.0, 20.0), R=(0.01, 0.95),
              a=(0.5, 2.0),       b=(-0.2, 0.2))      # 限制厚度在合理范围

# 图像与输出
FIG_DPI = 140
RANDOM_SEED = 2025
# ===========================================================

np.random.seed(RANDOM_SEED)

def read_two_column_table(path, has_header=True):
    ext = os.path.splitext(path)[1].lower()
    if ext in [".xlsx", ".xls"]:
        df = pd.read_excel(path, header=0 if has_header else None)
    elif ext in [".csv", ".txt"]:
        df = pd.read_csv(path, header=0 if has_header else None)
    else:
        raise ValueError("仅支持 .xlsx/.xls/.csv/.txt 文件")

    if df.shape[1] < 2:
        raise ValueError("文件列数不足：需至少两列（波数, 反射率）")

    # 前两列：波数, 反射率
    nu = np.asarray(df.iloc[:, 0], dtype=float)         # cm^-1
    Rm = np.asarray(df.iloc[:, 1], dtype=float)         # 可能是%或0-1
    return nu, Rm, df

def build_n_of_nu(source, const_value=None, table_path=None):
    """
    返回 n(ν) 的可调用函数：
    - const: 返回常数
    - table: 读取表格，支持两种自变量：
             1) 列名包含 'wavenumber' -> 直接以波数插值
             2) 列名包含 'wavelength' -> 以波长(μm)插值（内部转换：λ=1/ν(cm) -> μm）
    表中需有列 'n' 或第2列为 n
    """
    if source == "const":
        if const_value is None:
            raise ValueError("N_SOURCE='const' 但未给定 N_CONST")
        return lambda nu: const_value * np.ones_like(nu, dtype=float)

    elif source == "table":
        if table_path is None or not os.path.exists(table_path):
            raise ValueError("N_SOURCE='table' 但 N_TABLE_PATH 不存在")

        df = pd.read_csv(table_path) if table_path.lower().endswith(".csv") else pd.read_excel(table_path)
        cols_lower = [str(c).strip().lower() for c in df.columns]

        # 找 n 列
        if "n" in cols_lower:
            n_col = "n"
        else:
            n_col = df.columns[1]  # 容错：取第2列为 n
        n_vals = np.asarray(df[n_col], dtype=float)

        # 自变量：优先识别 wavenumber 或 wavelength
        if any("wavenumber" in c or "cm-1" in c for c in cols_lower):
            x_col = [c for c in df.columns if ("wavenumber" in str(c).lower()) or ("cm-1" in str(c).lower())][0]
            x = np.asarray(df[x_col], dtype=float)  # cm^-1
            # 直接以波数插值
            f = interp1d(x, n_vals, kind="cubic", bounds_error=False, fill_value="extrapolate")
            return lambda nu: f(nu)

        elif any("wavelength" in c for c in cols_lower):
            x_col = [c for c in df.columns if "wavelength" in str(c).lower()][0]
            lam_um = np.asarray(df[x_col], dtype=float)  # μm
            # 以波长(μm)为自变量的插值函数；内部把 ν->λ
            f = interp1d(lam_um, n_vals, kind="cubic", bounds_error=False, fill_value="extrapolate")
            def n_of_nu(nu):
                # ν[cm^-1] -> λ[cm] = 1/ν -> λ[μm] = 1e4 / ν
                lam_um_q = 1e4 / np.asarray(nu, dtype=float)
                return f(lam_um_q)
            return n_of_nu
        else:
            raise ValueError("折射率表需包含 'wavenumber' 或 'wavelength' 列（或其别名）")

    else:
        raise ValueError("N_SOURCE 只能为 'const' 或 'table'")

def auto_percent_to_unit(Rm):
    """若数据看起来是百分比，自动换算为 0-1 区间。"""
    Rm = np.asarray(Rm, dtype=float)
    if np.nanmax(Rm) > 1.5:  # 粗略判定
        return Rm / 100.0, True
    return Rm, False

def apply_masks(nu, y, bands):
    """掩蔽指定区间，返回掩蔽后的 (nu, y)"""
    mask = np.ones_like(nu, dtype=bool)
    for lo, hi in bands:
        mask &= ~((nu >= lo) & (nu <= hi))
    return nu[mask], y[mask], mask

def airy_reflectance(nu, d_um, R, nfunc, alpha_deg):
    """
    Airy 多光束反射率（对称等效 R 的简化型）
    nu: 波数 cm^-1
    d_um: 厚度 μm
    R: 等效单次反射率(0~1)
    nfunc: n(ν)
    alpha_deg: 入射角(度)
    返回：R_eff(nu)
    """
    n = nfunc(nu)  # 折射率 vs ν
    alpha = np.deg2rad(alpha_deg)
    # 薄膜内的折射角（近似：忽略色散角度变化也可；若需严格，可用 Snell: n0*sinα = n*sinθ）
    # 这里保守起见使用 Snell：空气 n0≈1
    sin_theta = np.sin(alpha) / np.maximum(n, 1e-8)
    sin_theta = np.clip(sin_theta, -1+1e-9, 1-1e-9)
    theta = np.arcsin(sin_theta)
    cos_theta = np.cos(theta)

    # 2δ = 4π n d cosθ * ν；注意单位：d[μm] -> d[cm] = d*1e-4
    d_cm = d_um * 1e-4
    two_delta = 4.0 * np.pi * n * d_cm * cos_theta * nu

    # Airy 反射率（与文献里等价的常见形式）
    # R_eff = (R * (1 - 2 cos(2δ) + R)) / (1 - 2R cos(2δ) + R**2)
    c = np.cos(two_delta)
    num = R * (1 - 2*c + R)
    den = 1 - 2*R*c + R**2
    return num / np.maximum(den, 1e-12)

def model_R(nu, p, nfunc, alpha_deg):
    """带幅度/基线的测量模型"""
    d_um, R, a, b = p
    R_theory = airy_reflectance(nu, d_um=d_um, R=R, nfunc=nfunc, alpha_deg=alpha_deg)
    return a * R_theory + b

def residuals(p, nu, y_obs, nfunc, alpha_deg):
    return model_R(nu, p, nfunc, alpha_deg) - y_obs

def fit_airy(nu_fit, R_fit, nfunc, alpha_deg, init, bounds):
    p0 = np.array([init["d_um"], init["R"], init["a"], init["b"]], dtype=float)
    lower = np.array([bounds["d_um"][0], bounds["R"][0], bounds["a"][0], bounds["b"][0]])
    upper = np.array([bounds["d_um"][1], bounds["R"][1], bounds["a"][1], bounds["b"][1]])

    res = least_squares(
        residuals, p0,
        bounds=(lower, upper),
        args=(nu_fit, R_fit, nfunc, alpha_deg),
        method="trf",
        max_nfev=20000,
        ftol=1e-12, xtol=1e-12, gtol=1e-12
    )
    return res

def main():
    # 1) 读取数据
    nu_raw, R_raw, df = read_two_column_table(FILE_PATH, HAS_HEADER)

    # 2) 基本清洗：按波数区间截取
    ok = (nu_raw >= NUMIN) & (nu_raw <= NUMAX) & np.isfinite(R_raw)
    nu = nu_raw[ok].astype(float)
    Rm = R_raw[ok].astype(float)

    # 3) 百分比->单位化
    Rm, used_percent = auto_percent_to_unit(Rm)

    # 4) 掩蔽强吸收带
    nu_fit, R_fit, mask_used = apply_masks(nu, Rm, MASK_BANDS)

    # 5) 构建 n(ν)
    nfunc = build_n_of_nu(N_SOURCE, const_value=N_CONST, table_path=N_TABLE_PATH)

    # 6) 拟合
    res = fit_airy(nu_fit, R_fit, nfunc, ALPHA_DEG, INIT, BOUNDS)
    d_um, R_eq, a, b = res.x
    print("\n====== Airy 全谱拟合结果 ======")
    print(f"厚度 d (μm): {d_um:.5f}")
    print(f"等效反射率 R : {R_eq:.5f}")
    print(f"幅度缩放 a   : {a:.5f}")
    print(f"基线偏置 b   : {b:.5f}")
    print(f"最小二乘 ||res||2: {np.linalg.norm(res.fun):.6g}")
    print(f"迭代终止原因: {res.message}")

    # 7) 可视化
    print("\n正在生成图像...")
    
    # 主拟合图
    plt.figure(figsize=(10, 6), dpi=FIG_DPI)
    plt.plot(nu, Rm, lw=1, label="测量数据", color='blue', alpha=0.7)
    plt.scatter(nu[~mask_used], Rm[~mask_used], s=8, alpha=0.7, label="掩蔽区(不参与拟合)", color='red')
    plt.plot(nu_fit, model_R(nu_fit, res.x, nfunc, ALPHA_DEG), lw=2, label="Airy拟合", color='green')
    plt.gca().invert_xaxis()  # 习惯：波数从大到小
    plt.xlabel("波数 ν (cm-1)")
    plt.ylabel("反射率")
    t = f"Airy全谱拟合  d={d_um:.3f} μm,  R={R_eq:.3f},  a={a:.3f},  b={b:.3f}"
    if used_percent:
        t += "（原始为%）"
    plt.title(t, fontsize=12)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # 保存主图
    plt.savefig('airy_fit_result.png', dpi=300, bbox_inches='tight')
    print("主拟合图已保存为: airy_fit_result.png")

    # 残差图
    plt.figure(figsize=(10, 4), dpi=FIG_DPI)
    y_fit = model_R(nu_fit, res.x, nfunc, ALPHA_DEG)
    plt.plot(nu_fit, (y_fit - R_fit), lw=1, color='purple')
    plt.gca().invert_xaxis()
    plt.axhline(0, color="k", lw=0.8)
    plt.xlabel("波数 ν (cm-1)")
    plt.ylabel("残差")
    plt.title("拟合残差")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # 保存残差图
    plt.savefig('airy_residuals.png', dpi=300, bbox_inches='tight')
    print("残差图已保存为: airy_residuals.png")
    
    # 显示图像
    plt.show()
    print("图像显示完成")

if __name__ == "__main__":
    main()
