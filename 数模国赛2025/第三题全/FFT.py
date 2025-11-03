# ========================== Part 1. 输入与物理参数 ==========================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
from scipy.signal import savgol_filter

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ---- 1.1 文件与列名配置（Excel或CSV都可以；若是CSV请用 pd.read_csv）----
FILE_PATH = r"C:\Users\Cloud\Desktop\test1\附件4.xlsx"
COL_WAVENUM = 0   # 波数列索引（或改成列名，如 '波数 (cm-1)'）
COL_REFLECT = 1   # 反射率列索引（或改成列名，如 '反射率 (%)'）

# ---- 1.2 物理参数：入射角与折射率模型 ----
ALPHA_DEG = 15.0  # 入射角（度）
NU_MIN, NU_MAX = 400.0, 4000.0  # 仅分析这个波数区间（cm^-1）

def n1_of_nu(nu):
    """
    折射率模型 n1(ν)：
    - 若近似常数，直接返回常数（如 3.42）
    - 若有色散公式，请把公式写入并确保支持数组输入
    """
    return 3.5

# 代表波数（用于快速厚度估计时取 n1 的代表值；可改成带权平均）
NU_STAR = 0.5 * (NU_MIN + NU_MAX)

# ============================ Part 2. 数据清洗 ==============================
def read_spectrum(path, col_nu=0, col_R=1):
    """读取Excel/CSV的两列：波数ν（cm^-1）与反射率R（%或无量纲）"""
    if path.lower().endswith(".csv"):
        df = pd.read_csv(path)
    else:
        df = pd.read_excel(path)
    nu = df.iloc[:, col_nu].to_numpy(dtype=float)
    R  = df.iloc[:, col_R].to_numpy(dtype=float)
    return nu, R

def clean_spectrum(nu, R, nu_min=400.0, nu_max=4000.0,
                   remove_outlier=True, smooth=False, sg_order=3, sg_frac=0.15):
    """
    清洗步骤：
    1) 排序；2) 仅保留 [nu_min, nu_max]；3) 处理异常R（<=0或>100）；
    4) 可选轻度平滑（Savitzky-Golay）；5) 去趋势（减滑动平均）。
    返回：裁剪后的等长数组 (nu_clip, R_clean)
    """
    # 2.1 排序
    order = np.argsort(nu)
    nu, R = nu[order], R[order]

    # 2.2 保留区间
    m = (nu >= nu_min) & (nu <= nu_max)
    nu, R = nu[m], R[m]

    # 2.3 处理明显异常点（可根据实际数据调整阈值）
    if remove_outlier:
        mask_valid = np.isfinite(R)
        # 如果是百分比数据，允许 0 < R <= 100；否则允许 0 < R <= 1.2（容差）
        if R[mask_valid].max() > 2:  # 大概率是百分比
            mask_valid &= (R > 0) & (R <= 100)
            # 线性插值替代异常/缺失
            f = interp1d(nu[mask_valid], R[mask_valid], kind="linear", fill_value="extrapolate")
            R = f(nu)
        else:
            mask_valid &= (R > 0) & (R <= 1.2)
            f = interp1d(nu[mask_valid], R[mask_valid], kind="linear", fill_value="extrapolate")
            R = f(nu)

    # 2.4 可选平滑（轻度；窗口长度=条纹周期的~15%）
    if smooth:
        N = len(nu)
        # 估计条纹主峰尺度对应的 Δν ≈ 1/Δ，先取保守窗口（不依赖Δ）
        win = max(7, int(np.floor(sg_frac * N)))
        if win % 2 == 0: win += 1
        R = savgol_filter(R, window_length=win, polyorder=sg_order)

    # 2.5 去趋势：减滑动平均（抑制 DC/缓慢漂移）
    N = len(nu)
    k = max(5, N // 50)
    kernel = np.ones(k) / k
    baseline = np.convolve(R, kernel, mode='same')
    R_detrend = R - baseline

    return nu, R_detrend

# ===================== Part 3. 傅里叶变换与厚度估计 =======================
def rfft_to_pathdiff(nu, R, N_uniform=4096, zeropad_factor=4):
    """
    将 R(ν) → 等步长重采样 → 乘窗 → rFFT
    返回：
      Delta: 等效光程差轴（cm）
      Amp  : 归一化幅度谱（正半轴，不含DC）
    """
    # 3.1 等步长重采样
    nu_uniform = np.linspace(nu.min(), nu.max(), N_uniform)
    R_uniform = interp1d(nu, R, kind="cubic", fill_value="extrapolate")(nu_uniform)

    # 3.2 窗函数（汉宁窗）抑制旁瓣
    win = np.hanning(N_uniform)
    R_win = R_uniform * win

    # 3.3 rFFT + 频率轴（单位：cm；即等效光程差Δ）
    Nfft = int(zeropad_factor * N_uniform)
    dnu  = (nu_uniform[-1] - nu_uniform[0]) / (N_uniform - 1)  # cm^-1
    fft_vals = np.fft.rfft(R_win, n=Nfft)
    Delta = np.fft.rfftfreq(Nfft, d=dnu)  # cm
    Amp = np.abs(fft_vals)

    # 3.4 去掉直流分量并归一化
    Delta, Amp = Delta[1:], Amp[1:]
    if Amp.max() > 0: Amp = Amp / Amp.max()

    # 一些诊断信息
    bw = nu_uniform[-1] - nu_uniform[0]
    print(f"[FFT] 等步长点数={N_uniform}, dν={dnu:.4f} cm^-1, 带宽={bw:.1f} cm^-1, Nfft={Nfft}")
    print(f"[FFT] Δ范围: {Delta.min():.5f} ~ {Delta.max():.3f} cm, Δ分辨率≈{1/bw:.5f} cm")

    return Delta, Amp, nu_uniform, R_uniform

def find_main_peak(Delta, Amp, Delta_lo=1e-3, Delta_hi=None):
    """在(Delta_lo, Delta_hi)内找最大峰；默认跳过极近0的泄漏"""
    if Delta_hi is None: Delta_hi = Delta.max()
    m = (Delta >= Delta_lo) & (Delta <= Delta_hi)
    if not np.any(m):  # 回退：全局最大
        idx = np.argmax(Amp)
        return Delta[idx], idx
    idx_local = np.argmax(Amp[m])
    idx = np.where(m)[0][idx_local]
    return Delta[idx], idx

def beta_from_alpha(alpha_deg, n_eff):
    """Snell：β = asin(sin α / n1)"""
    a = np.deg2rad(alpha_deg)
    s = np.clip(np.sin(a)/max(n_eff,1e-8), -1.0, 1.0)
    return np.arcsin(s)  # rad

def thickness_from_Delta(Delta_peak, alpha_deg, nu_star=NU_STAR):
    """由主峰Δ→厚度h（cm, μm），使用代表波数处的 n1 与 β"""
    n_eff = n1_of_nu(nu_star)
    beta  = beta_from_alpha(alpha_deg, n_eff)
    h_cm  = Delta_peak / (2.0 * n_eff * np.cos(beta))
    return h_cm, h_cm*1e4, n_eff, np.rad2deg(beta)

def plot_fft(Delta, Amp, Delta_peak=None, h_um=None, xlim=(0,0.05)):
    plt.figure(figsize=(10,6))
    plt.plot(Delta, Amp, lw=1.2)
    if Delta_peak is not None:
        plt.axvline(Delta_peak, color='r', ls='--')
        plt.legend()
    plt.xlim(*xlim)
    plt.xlabel("等效光程差 Δ / cm")
    plt.ylabel("归一化 FFT 幅度")
    plt.title("反射率谱的FFT分析")
    plt.grid(True, alpha=0.3)
    plt.show()

# =============================== 主流程 ====================================
if __name__ == "__main__":
    # 读取
    nu_raw, R_raw = read_spectrum(FILE_PATH, COL_WAVENUM, COL_REFLECT)
    print(f"[读取] 原始点数={len(nu_raw)}, 波数范围={nu_raw.min():.2f}~{nu_raw.max():.2f} cm^-1")

    # 清洗
    nu_cln, R_cln = clean_spectrum(
        nu_raw, R_raw,
        nu_min=NU_MIN, nu_max=NU_MAX,
        remove_outlier=True,
        smooth=False  # 如噪声重，可改为 True
    )
    print(f"[清洗] 点数={len(nu_cln)}, 区间={nu_cln.min():.2f}~{nu_cln.max():.2f} cm^-1")

    # FFT
    Delta, Amp, nu_uni, R_uni = rfft_to_pathdiff(nu_cln, R_cln,
                                                 N_uniform=4096,
                                                 zeropad_factor=4)

    # 找主峰（结合厚度先验设置搜索区间；示例：Δ∈[0.001, 0.03] cm）
    Delta_pk, _ = find_main_peak(Delta, Amp, Delta_lo=1e-3, Delta_hi=0.03)
    print(f"[FFT] 主峰 Δ = {Delta_pk:.6f} cm   (理论：Δ=2 n1 h cosβ)")

    # 快速厚度估计（使用 α 与 n1(ν*)）
    h_cm, h_um, n_eff, beta_deg = thickness_from_Delta(Delta_pk, ALPHA_DEG, NU_STAR)
    print(f"[参数] α={ALPHA_DEG:.2f}°,  n1({NU_STAR:.0f} cm^-1)={n_eff:.4f},  β={beta_deg:.2f}°")
    print(f"[快速估计] h ≈ {h_um:.2f} μm")

    # 画FFT谱
    plot_fft(Delta, Amp, Delta_peak=Delta_pk, h_um=h_um, xlim=(0,0.05))
