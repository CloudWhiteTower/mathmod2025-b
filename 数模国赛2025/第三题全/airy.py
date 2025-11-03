# ======================= A. 输入：表格、入射角、折射率 =======================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
from scipy.optimize import least_squares

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# —— 文件与列配置 ——
FILE_PATH = r"附件4.xlsx"  # 两列：波数(cm^-1)、反射率
COL_WAVENUM, COL_REFLECT = 0, 1

# —— 物理设置 ——
ALPHA_DEG = 15.0        # 入射角 α（度）
NU_MIN, NU_MAX = 400, 4000   # 拟合波数范围
USE_PERCENT_AUTO = True      # 自动识别是否为百分比

# —— 折射率模型：改成你的 n1(ν)（支持数组）
def n1_of_nu(nu):
    # 若近似常数，直接返回常数；若有色散公式，填在这里（支持数组输入）
    return 3.42

# ============================= B. 数据处理（可选） =============================
def read_spectrum(path, col_nu=0, col_R=1, auto_percent=True):
    df = pd.read_excel(path) if path.lower().endswith(".xlsx") else pd.read_csv(path)
    nu = df.iloc[:, col_nu].to_numpy(float)
    R  = df.iloc[:, col_R].to_numpy(float)

    # 排序与裁剪
    idx = np.argsort(nu)
    nu, R = nu[idx], R[idx]
    m = (nu >= NU_MIN) & (nu <= NU_MAX) & np.isfinite(R)
    nu, R = nu[m], R[m]

    # 归一化到 0~1（若是 0~100% 数据）
    if auto_percent and np.nanmax(R) > 2:
        R = R / 100.0

    # 轻度去趋势（减滑动平均；很弱，不会改条纹）
    N = len(nu)
    if N >= 50:
        k = max(5, N // 50)
        baseline = np.convolve(R, np.ones(k)/k, mode='same')
        R = R - baseline

    # 插值到等步长，便于数值稳定（非必须，但通常更稳）
    N_uniform = 4096 if len(nu) < 4096 else len(nu)
    nu_u = np.linspace(nu.min(), nu.max(), N_uniform)
    R_u  = interp1d(nu, R, kind="cubic", fill_value="extrapolate")(nu_u)
    return nu_u, R_u

# ============================ C. Airy 全谱拟合 ================================
def beta_from_alpha(alpha_deg, n1):
    a = np.deg2rad(alpha_deg)
    s = np.clip(np.sin(a)/np.maximum(n1,1e-12), -1.0, 1.0)
    return np.arcsin(s)  # rad

def delta_phase(nu, h_cm, alpha_deg):
    # nu: cm^-1, h_cm: cm
    n1 = n1_of_nu(nu)
    beta = beta_from_alpha(alpha_deg, n1)
    return 2*np.pi*nu * (2*n1*h_cm*np.cos(beta))

def airy_reflectance(nu, h_cm, R01, R12, alpha_deg):
    """
    Airy 反射率（无损近似；R01/R12 为等效界面反射率）
    R(ν) = [R01 + R12 - 2*sqrt(R01 R12)*cos(2δ)] / [1 + R01*R12 - 2*sqrt(R01 R12)*cos(2δ)]
    注意：δ = 2π ν (2 n1 h cosβ)
    """
    delta = delta_phase(nu, h_cm, alpha_deg)
    c = np.cos(2*delta)
    a = np.sqrt(np.maximum(R01,0)*np.maximum(R12,0))
    num = R01 + R12 - 2*a*c
    den = 1.0 + R01*R12 - 2*a*c
    return num/np.maximum(den, 1e-12)

def model_with_gain_bias(nu, h_cm, R01, R12, alpha_deg, a_gain, b_bias):
    return a_gain * airy_reflectance(nu, h_cm, R01, R12, alpha_deg) + b_bias

# —— 厚度初值：粗网格扫描选最优初值 ——
def initial_guess_without_fft(nu, R, alpha_deg,
                              h_min_um=2.0, h_max_um=200.0, num_grid=50,
                              R01_0=0.08, R12_0=0.08):
    """
    在 [h_min, h_max] μm 做对数均匀扫描，固定 R01/R12，a=1,b=0，
    选择残差最小的 h 作为初值，再进入非线性精化。
    """
    hs_um = np.logspace(np.log10(h_min_um), np.log10(h_max_um), num_grid)
    best_h, best_cost = None, np.inf
    for h_um in hs_um:
        h_cm = h_um * 1e-4
        Rm = model_with_gain_bias(nu, h_cm, R01_0, R12_0, alpha_deg, a_gain=1.0, b_bias=0.0)
        cost = np.mean((R - Rm)**2)
        if cost < best_cost:
            best_cost, best_h = cost, h_cm
    return best_h if best_h is not None else (h_min_um*1e-4)

def fit_airy_full(nu, R, alpha_deg,
                  h0_cm=None, R01_0=0.08, R12_0=0.08, a0=1.0, b0=0.0):
    """
    非线性最小二乘：拟合参数 [h, R01, R12, a, b]
    - 自动给 h 初值（若 h0_cm 为 None）。
    """
    if h0_cm is None:
        h0_cm = initial_guess_without_fft(nu, R, alpha_deg)

    def resid(p):
        h_cm, R01, R12, a_gain, b_bias = p
        h_cm = np.abs(h_cm)  # 厚度为正
        R01  = np.clip(R01, 0.0, 0.8)
        R12  = np.clip(R12, 0.0, 0.8)
        Rm   = model_with_gain_bias(nu, h_cm, R01, R12, alpha_deg, a_gain, b_bias)
        return Rm - R

    p0 = np.array([h0_cm, R01_0, R12_0, a0, b0])
    lb = [0.0, 0.0, 0.0, 0.2, -0.5]
    ub = [0.05, 0.8, 0.8, 2.0,  0.5]  # h上限=0.05 cm=500 μm，可按需要调整
    res = least_squares(resid, p0, bounds=(lb, ub), max_nfev=8000, verbose=0)
    return res

# ================================ 主流程 =================================
if __name__ == "__main__":
    # A. 读取 & B.（轻量）数据处理
    nu_u, R_u = read_spectrum(FILE_PATH, COL_WAVENUM, COL_REFLECT, auto_percent=USE_PERCENT_AUTO)
    print(f"[数据] 点数={len(nu_u)}, ν范围={nu_u.min():.1f}~{nu_u.max():.1f} cm^-1")

    # C. Airy 拟合（无 FFT）
    res = fit_airy_full(nu_u, R_u, ALPHA_DEG)
    h_cm, R01, R12, a_gain, b_bias = res.x
    h_um = h_cm * 1e4

    print(f"[结果] 厚度 h = {h_um:.2f} μm")
    print(f"[结果] R01 = {R01:.3f}, R12 = {R12:.3f}, 增益 a = {a_gain:.3f}, 偏置 b = {b_bias:.3f}")
    print(f"[诊断] 残差RMSE = {np.sqrt(np.mean(res.fun**2)):.4e}, 成功={res.success}")

    # 可视化：谱 & 拟合 & 残差
    R_fit = model_with_gain_bias(nu_u, h_cm, R01, R12, ALPHA_DEG, a_gain, b_bias)

    plt.figure(figsize=(10,5))
    plt.plot(nu_u, R_u,  lw=1.0, label="实验谱（处理后）")
    plt.plot(nu_u, R_fit, lw=1.6, label="Airy 拟合")
    plt.xlabel("波数 ν / cm$^{-1}$"); plt.ylabel("反射率（归一化）")
    plt.title("Airy 全谱拟合"); plt.grid(True, alpha=0.3); plt.legend()

    plt.figure(figsize=(10,3))
    plt.plot(nu_u, R_u - R_fit, lw=1.0)
    plt.xlabel("波数 ν / cm$^{-1}$"); plt.ylabel("残差")
    plt.title("拟合残差（理想应近似白噪声）"); plt.grid(True, alpha=0.3)
    plt.show()
