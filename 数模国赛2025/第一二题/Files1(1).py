import pandas as pd
import numpy as np
from scipy import interpolate
from scipy.signal import find_peaks, detrend
from scipy.fft import fft
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.family'] = 'SimHei'  # 使用黑体
plt.rcParams['axes.unicode_minus'] = False  # 正常显示负号


def main():
    # 参数设置
    a = 15  # 入射角(度)
    absorb_band = [800, 1100]  # 高吸收区
    h_count = 100  # 取多少个相邻极小对来算厚度
    
    # 读入反射谱（波数-反射率）
    T = pd.read_excel("附录2\平滑的数据二.xlsx", skiprows=1, nrows=7468)
    T = T.iloc[:, :2]
    T.columns = ['WN', 'REF']
    x = T['WN'].values
    y = T['REF'].values
    
    # 透明区掩码（排除 800–1100 cm^-1）
    mask = (x < absorb_band[0]) | (x > absorb_band[1])
    x2 = x[mask]
    y2 = y[mask]
    print(f"透明区域点数: {len(x2)}, 总点数: {len(x)}")
    
    # 读入折射率表并插值 n(λ)
    Tn = pd.read_excel("工作簿1.xlsx")
    Tn.columns = ['Wl', 'n']
    
    # 只取折射率n大于2.5的数据
    Tn_filtered = Tn[Tn['n'] > 2.5].copy()
    
    # 去除重复的波长值，取平均值
    Tn_clean = Tn_filtered.groupby('Wl')['n'].mean().reset_index()
    Tn_sorted = Tn_clean.sort_values('Wl').reset_index(drop=True)

    
    # 使用PCHIP高精度插值方法
    fit_n = interpolate.PchipInterpolator(Tn_sorted['Wl'].values, Tn_sorted['n'].values)
    lambda2 = 1e4 / x2  # μm
    n2 = fit_n(lambda2)
    
    # 检测极值点
    from scipy.signal import argrelextrema
    idx_min = argrelextrema(y2, np.less, order=10)[0]
    idx_max = argrelextrema(y2, np.greater, order=10)[0]
    
    x_min = x2[idx_min]
    y_min = y2[idx_min]
    x_max = x2[idx_max]
    y_max = y2[idx_max]

    # 计算厚度（用相邻极小；核心公式，单位 cm）
    print("计算厚度...")
    n_min = fit_n(1e4 / x_min)
    s_min = x_min * np.sqrt(n_min**2 - np.sin(np.radians(a))**2)  # σ * n * cosθ'
    
    # 相邻极小对
    K = min(len(s_min) - 1, h_count)
    h = np.full(K, np.nan)
    
    for k in range(K):
        h[k] = 1 / (2 * (s_min[k+1] - s_min[k]))  # cm
    
    H_cm = np.nanmean(h)
    H_um = 1e4 * H_cm  # 转换为微米
    
    # 为每个极小值计算对应的厚度
    # 每个极小值对应其与下一个极小值之间的厚度
    min_thickness = np.full(len(x_min), np.nan)
    for i in range(len(x_min) - 1):
        min_thickness[i] = h[i] if i < len(h) else np.nan
    
    # 输出结果
    print(f"\n=== 分析结果 ===")
    print(f"找到极小 {len(x_min)} 个、极大 {len(x_max)} 个（已排除 {absorb_band[0]}–{absorb_band[1]} cm^-1）")
    print(f"相邻极小对参与计算 {K} 个；厚度 H = {H_um:.2f} μm")
    
    # 输出每个极小值对应的厚度
    print(f"\n=== 每个极小值对应的厚度 ===")
    for i in range(len(x_min)):
        if not np.isnan(min_thickness[i]):
            print(f"极小值 {i+1:2d}: 波数={x_min[i]:8.2f} cm⁻¹, 厚度={min_thickness[i]*1e4:8.2f} μm")
        else:
            print(f"极小值 {i+1:2d}: 波数={x_min[i]:8.2f} cm⁻¹, 厚度=无数据")
    
    # 创建结果表格
    
    # 极小值结果
    if len(x_min) > 0:
        min_df = pd.DataFrame({
            '波数(WN)': x_min,
            '反射率': y_min,
            '折射率(n)': n_min,
            'σ值': s_min,
            '厚度_h(cm)': min_thickness,
            '厚度_h(μm)': min_thickness * 1e4
        })

    
    # 极大值结果
    if len(x_max) > 0:
        n_max = fit_n(1e4 / x_max)
        max_df = pd.DataFrame({
            '波数(WN)': x_max,
            '反射率': y_max,
            '折射率(n)': n_max
        })
    
    # 厚度计算结果
    thickness_df = pd.DataFrame({
        '相邻对索引': range(K),
        '厚度_h(cm)': h,
        '厚度_h(μm)': h * 1e4,
        '是否有效': ~np.isnan(h)
    })

    
    # 保存结果到Excel文件
    print("\n保存结果到Excel文件...")
    with pd.ExcelWriter('分析结果.xlsx', engine='openpyxl') as writer:
        if len(x_min) > 0:
            min_df.to_excel(writer, sheet_name='极小值', index=False)
        if len(x_max) > 0:
            max_df.to_excel(writer, sheet_name='极大值', index=False)
        thickness_df.to_excel(writer, sheet_name='厚度计算', index=False)
    
    print("结果已保存到 '分析结果.xlsx'")
    
    # 可视化核对
    print("绘制分析图形...")
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # 子图1: 反射谱与极值检测结果
    ax1 = axes[0, 0]
    ax1.plot(x, y, 'b-', alpha=0.8, linewidth=1, label='反射谱')
    ax1.plot(x_min, y_min, 'ro', markersize=4, linewidth=1.2, label='极小值')
    ax1.plot(x_max, y_max, 'g^', markersize=4, linewidth=1.2, label='极大值')
    ax1.axvline(absorb_band[0], color='k', linestyle='--', alpha=0.7, label=f'吸收区边界')
    ax1.axvline(absorb_band[1], color='k', linestyle='--', alpha=0.7)
    ax1.set_xlabel('波数 (cm⁻¹)')
    ax1.set_ylabel('反射率')
    ax1.set_title('极值检测结果')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 子图2: 透明区域放大图
    ax2 = axes[0, 1]
    ax2.plot(x2, y2, 'b-', alpha=0.8, linewidth=1, label='透明区域数据')
    ax2.plot(x_min, y_min, 'ro', markersize=4, linewidth=1.2, label='极小值')
    ax2.plot(x_max, y_max, 'g^', markersize=4, linewidth=1.2, label='极大值')
    ax2.set_xlabel('波数 (cm⁻¹)')
    ax2.set_ylabel('反射率')
    ax2.set_title('透明区域极值检测')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 子图3: 折射率插值对比
    ax3 = axes[1, 0]
    ax3.plot(Tn['Wl'], Tn['n'], 'ro', markersize=2, alpha=0.5, label='原始折射率数据')
    ax3.plot(Tn_sorted['Wl'], Tn_sorted['n'], 'go', markersize=3, alpha=0.8, label='过滤后数据(n>2.5)')
    ax3.plot(lambda2, n2, 'b-', alpha=0.8, linewidth=2, label='高精度插值结果')
    ax3.set_xlabel('波长 (μm)')
    ax3.set_ylabel('折射率')
    ax3.set_title('折射率高精度插值')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 子图4: 厚度计算分布
    ax4 = axes[1, 1]
    valid_h = h[~np.isnan(h)]
    if len(valid_h) > 0:
        ax4.hist(valid_h * 1e4, bins=min(10, len(valid_h)), alpha=0.7, edgecolor='black')
        ax4.axvline(H_um, color='red', linestyle='--', linewidth=2, label=f'平均厚度: {H_um:.2f} μm')
        ax4.set_xlabel('厚度 (μm)')
        ax4.set_ylabel('频次')
        ax4.set_title('厚度分布')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
    else:
        ax4.text(0.5, 0.5, '无有效厚度数据', ha='center', va='center', transform=ax4.transAxes)
        ax4.set_title('厚度分布')
    
    plt.tight_layout()
    plt.savefig('分析结果.png', dpi=300, bbox_inches='tight')
    plt.show()
    
if __name__ == "__main__":
    main()