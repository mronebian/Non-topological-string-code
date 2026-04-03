import numpy as np
from scipy.integrate import solve_bvp
import os
import time
from joblib import Parallel, delayed
import warnings

warnings.filterwarnings("ignore")

# ==========================================
# 1. 物理参数设置  (Lambda 体系)
# ==========================================
R_max = 50.0
N_grid = 1000

N_list = [3.0]
g_Zp_list = [1.0592]

# 扫描参数范围 (根据你的物理需求调整)
lambda1_list = sorted(
    [
        0.15,
    ]
)
lambda2_list = sorted(
    [
        0.15,
    ]
)
lambda3_list = [-0.145]
lambda5_list = [0.15]  # 对应之前的 beta5
theta_list = [np.pi / 4]
# theta_list = [1.107149]


# ==========================================
# 2. 核心 BVP 求解函数
# ==========================================
def solve_for_parameter_set(N_val, gZp, L2, L3, L5, th):
    """
    固定 L3, L5, theta，沿 L1 支线进行参数延续法求解
    """
    folder_name = f"vortex_N_{N_val:.2f}_gZp_{gZp:.4f}"
    os.makedirs(folder_name, exist_ok=True)

    # 预计算常数
    c2 = np.cos(th) ** 2
    s2 = np.sin(th) ** 2
    zeta_inf = -N_val / gZp

    # --- 统一转换 beta3 和 beta5 ---
    # 公式: beta = (N^2 * lambda) / (g_Zp^2)
    b2 = (N_val**2 * L2) / (gZp**2)
    b3 = (N_val**2 * L3) / (gZp**2)
    b5 = (N_val**2 * L5) / (gZp**2)

    x_mesh = np.linspace(1e-4, R_max, 500)
    y_guess = np.zeros((6, x_mesh.size))
    y_guess[0], y_guess[2] = np.tanh(x_mesh), np.tanh(x_mesh)
    y_guess[1], y_guess[3] = 1.0 / np.cosh(x_mesh) ** 2, 1.0 / np.cosh(x_mesh) ** 2
    y_guess[4] = zeta_inf * (1 - np.exp(-x_mesh))
    y_guess[5] = zeta_inf * np.exp(-x_mesh)

    x_out = np.linspace(0.0, R_max, N_grid + 1)

    for L1 in lambda1_list:
        # --- 转换 beta1 和 beta2 ---
        b1 = (N_val**2 * L1) / (gZp**2)

        def ode_system(x, y):
            f1, df1, f2, df2, z, dz = y
            mixed = c2 * f1**2 + s2 * f2**2
            gauge = 1.0 + (gZp / N_val) * z
            centrifugal = gauge**2 / x**2

            d2f1 = (
                -df1 / x
                + centrifugal * f1
                + b1 * c2 * (f1**2 - 1) * f1
                + b3 * (mixed - 1) * f1
                + b5 * s2 * (f1 * f2 - 1) * f2
            )
            d2f2 = (
                -df2 / x
                + centrifugal * f2
                + b2 * s2 * (f2**2 - 1) * f2
                + b3 * (mixed - 1) * f2
                + b5 * c2 * (f1 * f2 - 1) * f1
            )
            d2z = dz / x + (2.0 * N_val / gZp + 2.0 * z) * mixed
            return np.vstack((df1, d2f1, df2, d2f2, dz, d2z))

        def bc(ya, yb):
            return np.array(
                [ya[0], ya[2], ya[4], yb[0] - 1.0, yb[2] - 1.0, yb[4] - zeta_inf]
            )

        sol = solve_bvp(ode_system, bc, x_mesh, y_guess, max_nodes=50000, tol=1e-5)

        if sol.success:
            x_mesh, y_guess = sol.x, sol.y
            f1_out, f2_out, z_out = (
                sol.sol(x_out)[0],
                sol.sol(x_out)[2],
                sol.sol(x_out)[4],
            )
            f1_out[0], f2_out[0], z_out[0] = 0.0, 0.0, 0.0

            # 文件名统一使用 Lambda 标识
            fname = os.path.join(
                folder_name,
                f"prof_L1_{L1:.3f}_L2_{L2:.3f}_L3_{L3:.3f}_L5_{L5:.3f}_th_{th:.3f}.dat",
            )
            with open(fname, "w") as f:
                f.write(
                    f"# xi \t f1 \t f2 \t zeta \t (L1={1:.4f}, L2={L2:4f} ,L3={L3:.4f}, L5={L5:.4f})\n"
                )
                for j in range(len(x_out)):
                    f.write(
                        f"{x_out[j]:.10f} {f1_out[j]:.10f} {f2_out[j]:.10f} {z_out[j]:.10f}\n"
                    )

            print(f"✅ L1={L1:.3f},L2={L2:3f} ,L3={L3:.3f}, L5={L5:.3f} 收敛")
        else:
            print(f"❌ L1={L1:.3f} 发散")
            break


# ==========================================
# 3. 主函数
# ==========================================
if __name__ == "__main__":
    start_time = time.time()
    tasks = []
    for N_val in N_list:
        for gZp in g_Zp_list:
            for L2 in lambda2_list:
                for L3 in lambda3_list:
                    for L5 in lambda5_list:
                        for th in theta_list:
                            tasks.append((N_val, gZp, L2, L3, L5, th))

    print(f"开始计算，总计 {len(tasks)} 条参数支线...")
    Parallel(n_jobs=-1)(delayed(solve_for_parameter_set)(*task) for task in tasks)
    print(f"\n🎉 全部完成！耗时: {time.time() - start_time:.2f} s")
