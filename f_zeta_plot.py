import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import os
import glob
import sys
import re
from matplotlib.ticker import MultipleLocator


def plot_vortex(dat_filepath):
    dir_name = os.path.dirname(dat_filepath)
    filename = os.path.basename(dat_filepath)

    # 1. 路径与输出准备
    plots_dir = os.path.join(dir_name, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    out_name = filename.replace("prof_", "plot_").replace(".dat", ".png")
    output_png = os.path.join(plots_dir, out_name)

    if os.path.exists(output_png):
        return

    # 2. 正则解析参数
    pattern = r"prof_L1_(.+?)_L2_(.+?)_L3_(.+?)_L5_(.+?)_th_(.+?)\.dat"
    match = re.search(pattern, filename)
    if not match:
        return

    # 3. 读取数据
    try:
        data = np.loadtxt(dat_filepath)
    except Exception as e:
        print(f"读取失败 {filename}: {e}")
        return

    if data.size == 0 or data.shape[1] < 4:
        return

    xi = data[:, 0]
    f1 = data[:, 1]
    f2 = data[:, 2]
    zeta = data[:, 3]

    # 4. 绘图逻辑
    fig = plt.figure(figsize=(10, 7))

    # [左边距, 底边距, 宽度, 高度] -> 必须与能量密度脚本完全一致
    rect = [0.12, 0.12, 0.76, 0.80]
    ax1 = fig.add_axes(rect)

    # --- 左轴：标量场 f1, f2 ---
    color1, color2 = "royalblue", "forestgreen"
    # ax1.plot(xi, f1, color=color1, linewidth=2.5, label=r"$\bar{f}_1 = \bar{f}_2$")
    ax1.plot(xi, f1, color=color1, linewidth=2.5, label=r"$\bar{f}_1$")
    ax1.plot(xi, f2, color=color2, linewidth=2.5, linestyle="--", label=r"$\bar{f}_2$")

    ax1.set_xlabel(r"$\xi$", fontsize=14)
    ax1.set_ylabel(r"$\bar{f}_{1,2}(\xi)$", fontsize=14, rotation=0, labelpad=25)

    f_max = max(np.max(f1), np.max(f2))
    f_min = min(np.min(f1), np.min(f2))
    f_range = f_max - f_min if f_max != f_min else 1.0
    ax1.set_ylim(f_min - 0.05 * f_range, f_max + 0.1 * f_range)

    ax1.set_xlim(0, 20)
    ax1.xaxis.set_major_locator(MultipleLocator(2.5))
    ax1.grid(True, linestyle="--", alpha=0.4)

    # --- 右轴：规范场 zeta ---
    ax_z = ax1.twinx()
    color_z = "crimson"
    ax_z.plot(
        xi, zeta, color=color_z, linestyle="-.", linewidth=2.0, label=r"$\bar{\zeta}$"
    )

    ax_z.set_ylabel(
        r"$\bar{{\zeta}}(\xi)$", color=color_z, fontsize=14, rotation=0, labelpad=25
    )
    ax_z.tick_params(axis="y", labelcolor=color_z)

    z_min, z_max = np.min(zeta), np.max(zeta)
    if not np.isclose(z_min, z_max):
        z_margin = (z_max - z_min) * 0.15
        ax_z.set_ylim(z_min - z_margin, z_max + z_margin)

    # 5. 图例
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines_z, labels_z = ax_z.get_legend_handles_labels()
    ax1.legend(
        lines1 + lines_z,
        labels1 + labels_z,
        loc="center right",
        frameon=True,
        fontsize=12,
    )

    # 6. 保存
    plt.savefig(output_png, dpi=300)
    plt.close()

    print(f"--- 绘图成功: {out_name} ---")


if __name__ == "__main__":
    vortex_dirs = sorted(glob.glob("vortex_N_*"))

    if not vortex_dirs:
        print("未找到任何数据文件夹 (vortex_N_*)。")
        sys.exit(1)

    print(f"🚀 开始批量处理数据并生成手动对齐图表...")

    total_count = 0
    for d in vortex_dirs:
        if os.path.isdir(d):
            dat_files = sorted(glob.glob(os.path.join(d, "prof_L1_*.dat")))
            if not dat_files:
                continue

            print(f"\n📁 正在进入目录: {d} (包含 {len(dat_files)} 个文件)")
            for dat_file in dat_files:
                plot_vortex(dat_file)
                total_count += 1

    print(f"\n🎉 处理完成！")
