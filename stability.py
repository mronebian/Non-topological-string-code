import numpy as np
import matplotlib.pyplot as plt
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
from scipy.integrate import solve_bvp
from joblib import Parallel, delayed
import matplotlib.patches as mpatches
import warnings

warnings.filterwarnings("ignore")

# ==========================================
# 1. 设置stable region的物理参数
# ==========================================
CONFIG = {
    "num_fdm": 1200,
    "num_bvp": 400,
    "grid_size": 5,
    "r_max": 60.0,
    "scan_x_name": "sW2",
    "scan_x_range": [0.1, 1.0],
    "scan_y_name": "lam",
    "scan_y_range": [0.1, 0.5],
    "fixed_params": {
        "beta1": 1.203, "beta2": 1.203, "beta3": -0.401,
        "beta4": 0.802, "beta5": 0.802, "beta_mix": np.arctan(2),
        "g_Z": 1.0592, "sW2": 0.23, "N": 3, "lam": 0.1,
        "dependent_param_1": 0.0
    }
}

#在这个区域我们可以规定各参数之间的关系
def apply_physics_relations(params):
    params["beta1"] = params["N"] ** 2 * params["lam"] / params["g_Z"] ** 2
    params["beta2"] = params["N"] ** 2 * params["lam"] / params["g_Z"] ** 2
    return params


def check_stability_for_point(j, current_params, f1_val, f1_prime, f2_val, f2_prime, zeta_val, zeta_prime, dr,
                              r_uniform, r_plus, r_minus):
    sW2 = current_params["sW2"]
    beta1, beta2, beta3 = current_params["beta1"], current_params["beta2"], current_params["beta3"]
    beta4, beta5 = current_params["beta4"], current_params["beta5"]
    mix, gz, N = current_params["beta_mix"], current_params["g_Z"], current_params["N"]

    main_diag_T = (r_plus + r_minus) / dr ** 2
    off_diag_T = -r_plus[:-1] / dr ** 2
    T_mat = sp.diags([off_diag_T, main_diag_T, off_diag_T], [-1, 0, 1])

    V_11 = (gz * (-1 / (N * (N - 1)) + 1 / (N - 1) * sW2) * zeta_val) ** 2 / r_uniform ** 2 + N / (N - 1) * (
                1 - sW2) * np.cos(mix) ** 2 * f1_val \
           + beta1 * np.cos(mix) ** 2 * (f1_val ** 2 - 1) + beta3 * (
                       np.cos(mix) ** 2 * (f1_val ** 2 - 1) + np.sin(mix) ** 2 * (f2_val ** 2 - 1)) + beta4 * np.sin(
        mix) ** 2 * f2_val ** 2
    V_22 = (gz * (-1 / (N * (N - 1)) + 1 / (N - 1) * sW2) * zeta_val) ** 2 / r_uniform ** 2 + N / (N - 1) * (
                1 - sW2) * np.sin(mix) ** 2 * f2_val \
           + beta2 * np.sin(mix) ** 2 * (f2_val ** 2 - 1) + beta3 * (
                       np.cos(mix) ** 2 * (f1_val ** 2 - 1) + np.sin(mix) ** 2 * (f2_val ** 2 - 1)) + beta4 * np.cos(
        mix) ** 2 * f1_val ** 2
    V_up = (gz / (N - 1) * (1 - sW2) * zeta_val) ** 2 / r_uniform ** 2 + 2 / (N - 1) * gz * (
                1 - sW2) * 1 / r_uniform * zeta_prime \
           + N / (N - 1) * (f1_val ** 2 * np.cos(mix) ** 2 + f2_val ** 2 * np.sin(mix) ** 2) * (1 - sW2)
    V_dn = (2 + gz / (N - 1) * (1 - sW2) * zeta_val) ** 2 / r_uniform ** 2 - 2 / (N - 1) * gz * (
                1 - sW2) * 1 / r_uniform * zeta_prime \
           + N / (N - 1) * (f1_val ** 2 * np.cos(mix) ** 2 + f2_val ** 2 * np.sin(mix) ** 2) * (1 - sW2)

    B_12 = (-beta4 * f1_val * f2_val + beta5 * (f1_val * f2_val - 1) + N / (N - 1) * (
                1 - sW2) * f1_val * f2_val) * np.sin(mix) * np.cos(mix)
    B_f1_up = np.sqrt(2 * N / (N - 1)) * np.sqrt(1 - sW2) * np.cos(mix) * (
                f1_prime + 1 / r_uniform * (f1_val * (1 + gz / N * zeta_val)))
    B_f1_dn = np.sqrt(2 * N / (N - 1)) * np.sqrt(1 - sW2) * np.cos(mix) * (
                -f1_prime + 1 / r_uniform * (f1_val * (1 + gz / N * zeta_val)))
    B_f2_up = np.sqrt(2 * N / (N - 1)) * np.sqrt(1 - sW2) * np.sin(mix) * (
                f2_prime + 1 / r_uniform * (f2_val * (1 + gz / N * zeta_val)))
    B_f2_dn = np.sqrt(2 * N / (N - 1)) * np.sqrt(1 - sW2) * np.sin(mix) * (
                -f2_prime + 1 / r_uniform * (f2_val * (1 + gz / N * zeta_val)))

    A11 = T_mat + sp.diags(r_uniform * V_11)
    A22 = T_mat + sp.diags(r_uniform * V_22)
    A33 = T_mat + sp.diags(r_uniform * V_up)
    A44 = T_mat + sp.diags(r_uniform * V_dn)

    A12_mat = sp.diags(r_uniform * B_12)
    A13_mat = sp.diags(r_uniform * B_f1_up)
    A14_mat = sp.diags(r_uniform * B_f1_dn)
    A23_mat = sp.diags(r_uniform * B_f2_up)
    A24_mat = sp.diags(r_uniform * B_f2_dn)
    Z = sp.csr_matrix((len(r_uniform), len(r_uniform)))

    D_diag = 1.0 / np.sqrt(r_uniform)
    D_mat = sp.diags(D_diag)
    D_full = sp.block_diag([D_mat, D_mat, D_mat, D_mat], format='csr')

    def is_stable(A_config):
        try:
            A_prime = D_full.dot(A_config).dot(D_full)
            vals, _ = eigsh(A_prime, k=1, which='SA', tol=1e-2)
            if vals[0] > 0: return 1.0
        except:
            pass
        return 0.0

    A_none = sp.bmat([[A11, Z, Z, Z], [Z, A22, Z, Z], [Z, Z, A33, Z], [Z, Z, Z, A44]], format='csr')
    st_none = is_stable(A_none)

    A_D12 = sp.bmat([[A11, A12_mat, Z, Z], [A12_mat, A22, Z, Z], [Z, Z, A33, Z], [Z, Z, Z, A44]], format='csr')
    st_D12 = is_stable(A_D12)

    A_B = sp.bmat([[A11, Z, A13_mat, A14_mat], [Z, A22, A23_mat, A24_mat], [A13_mat, A23_mat, A33, Z],
                   [A14_mat, A24_mat, Z, A44]], format='csr')
    st_B = is_stable(A_B)

    A_all = sp.bmat([[A11, A12_mat, A13_mat, A14_mat], [A12_mat, A22, A23_mat, A24_mat], [A13_mat, A23_mat, A33, Z],
                     [A14_mat, A24_mat, Z, A44]], format='csr')
    st_all = is_stable(A_all)

    return j, st_none, st_D12, st_B, st_all


def run_scan():
    grid_size = CONFIG["grid_size"]
    r_max = CONFIG["r_max"]
    num_fdm = CONFIG["num_fdm"]
    x_name, y_name = CONFIG["scan_x_name"], CONFIG["scan_y_name"]
    x_vals = np.linspace(CONFIG["scan_x_range"][0], CONFIG["scan_x_range"][1], grid_size)
    y_vals = np.linspace(CONFIG["scan_y_range"][0], CONFIG["scan_y_range"][1], grid_size)

    X, Y = np.meshgrid(x_vals, y_vals)
    reg_none, reg_D12, reg_B, reg_all = np.zeros_like(X), np.zeros_like(X), np.zeros_like(X), np.zeros_like(X)

    dr = r_max / num_fdm
    r_uniform = np.linspace(0.5 * dr, r_max - 0.5 * dr, num_fdm)
    r_plus, r_minus = r_uniform + 0.5 * dr, r_uniform - 0.5 * dr
    r_eval = np.linspace(1e-4, r_max, CONFIG["num_bvp"])
    y_guess = np.zeros((6, r_eval.size))

    print(f">>> 开始包含 2 种相互作用对比的扫描: X轴={x_name}, Y轴={y_name}")
    scan_order = list(range(len(y_vals)))
    scan_order.reverse()

    for step, i in enumerate(scan_order):
        row_params = CONFIG["fixed_params"].copy()
        row_params[y_name] = y_vals[i]
        row_params = apply_physics_relations(row_params)

        b1, b2, b3, b5 = row_params["beta1"], row_params["beta2"], row_params["beta3"], row_params["beta5"]
        cb, sb = np.cos(row_params["beta_mix"]), np.sin(row_params["beta_mix"])
        gz, N = row_params["g_Z"], row_params["N"]

        def fun(r, y):
            f1, df1, f2, df2, zeta, dzeta = y
            term_zeta = (1.0 + (gz / N) * zeta) ** 2
            rhs_f1 = b1 * cb ** 2 * (f1 ** 2 - 1) * f1 + b3 * (
                        cb ** 2 * f1 ** 2 + sb ** 2 * f2 ** 2 - 1) * f1 + b5 * sb ** 2 * (f1 * f2 - 1) * f2
            ddf1 = -(1 / r) * df1 + term_zeta * f1 / r ** 2 + rhs_f1
            rhs_f2 = b2 * sb ** 2 * (f2 ** 2 - 1) * f2 + b3 * (
                        cb ** 2 * f1 ** 2 + sb ** 2 * f2 ** 2 - 1) * f2 + b5 * cb ** 2 * (f1 * f2 - 1) * f1
            ddf2 = -(1 / r) * df2 + term_zeta * f2 / r ** 2 + rhs_f2
            rhs_zeta = (2 * N / gz) * (1.0 + (gz / N) * zeta) * (cb ** 2 * f1 ** 2 + sb ** 2 * f2 ** 2)
            ddzeta = (1 / r) * dzeta + rhs_zeta
            return np.vstack((df1, ddf1, df2, ddf2, dzeta, ddzeta))

        def bc(ya, yb):
            return np.array([ya[0], ya[2], ya[4], yb[0] - 1.0, yb[2] - 1.0, yb[4] + N / gz])

        y_guess[0], y_guess[1] = 1 - np.exp(-r_eval), np.exp(-r_eval)
        y_guess[2], y_guess[3] = 1 - np.exp(-r_eval), np.exp(-r_eval)
        y_guess[4], y_guess[5] = -N / gz * (1 - np.exp(-r_eval ** 2)), -N / gz * 2 * r_eval * np.exp(-r_eval ** 2)

        sol = solve_bvp(fun, bc, r_eval, y_guess, max_nodes=50000, tol=1e-3)

        if sol.success:
            y_uniform = sol.sol(r_uniform)
            f1_v, f1_p = y_uniform[0], y_uniform[1]
            f2_v, f2_p = y_uniform[2], y_uniform[3]
            zeta_v, zeta_p = y_uniform[4], y_uniform[5]

            if np.any(f1_v > 1.01) or np.any(f2_v > 1.01):
                #添加条件，筛出振荡解
                continue
        else:
            continue

        tasks = []
        for j in range(len(x_vals)):
            point_params = row_params.copy()
            point_params[x_name] = x_vals[j]
            point_params = apply_physics_relations(point_params)
            tasks.append((j, point_params))

        results = Parallel(n_jobs=-1)(
            delayed(check_stability_for_point)(j, p_params, f1_v, f1_p, f2_v, f2_p, zeta_v, zeta_p, dr, r_uniform,
                                               r_plus, r_minus)
            for j, p_params in tasks
        )

        for j, s_none, s_D12, s_B, s_all in results:
            reg_none[i, j] = s_none
            reg_D12[i, j] = s_D12
            reg_B[i, j] = s_B
            reg_all[i, j] = s_all

        if (step + 1) % 5 == 0:
            print(f"进度: {step + 1}/{grid_size} 行扫描完成...")

    return X, Y, reg_none, reg_D12, reg_B, reg_all, x_name, y_name


# ==========================================
# 2.  本征值计算
# ==========================================
def get_1d_eigenvalues():
    #设置画本征值的参数
    b1, b2, b3, b4, b5 = 1.203, 1.203, -1.16, 0.0, 1.203
    beta_ang = np.arctan(1)
    mix = np.arctan(1)
    cb, sb = np.cos(beta_ang), np.sin(beta_ang)
    g_Zp, N_v = 1.059, 3.0
    l_ang = 0

    r_max_bvp = 50.0
    r_eval = np.linspace(1e-4, r_max_bvp, 400)

    def fun(r, y):
        f1, df1, f2, df2, zeta, dzeta = y
        term_zeta = (1.0 + (g_Zp / N_v) * zeta) ** 2
        rhs_f1 = b1 * cb ** 2 * (f1 ** 2 - 1) * f1 + b3 * (
                    cb ** 2 * f1 ** 2 + sb ** 2 * f2 ** 2 - 1) * f1 + b5 * sb ** 2 * (f1 * f2 - 1) * f2
        ddf1 = -(1 / r) * df1 + term_zeta * f1 / r ** 2 + rhs_f1
        rhs_f2 = b2 * sb ** 2 * (f2 ** 2 - 1) * f2 + b3 * (
                    cb ** 2 * f1 ** 2 + sb ** 2 * f2 ** 2 - 1) * f2 + b5 * cb ** 2 * (f1 * f2 - 1) * f1
        ddf2 = -(1 / r) * df2 + term_zeta * f2 / r ** 2 + rhs_f2
        rhs_zeta = (2.0 * N_v / g_Zp) * (1.0 + (g_Zp / N_v) * zeta) * (cb ** 2 * f1 ** 2 + sb ** 2 * f2 ** 2)
        ddzeta = (1 / r) * dzeta + rhs_zeta
        return np.vstack((df1, ddf1, df2, ddf2, dzeta, ddzeta))

    zeta_inf = -N_v / g_Zp

    def bc(ya, yb):
        return np.array([ya[0], ya[2], ya[4], yb[0] - 1.0, yb[2] - 1.0, yb[4] - zeta_inf])

    y_guess = np.zeros((6, r_eval.size))
    y_guess[0], y_guess[1] = 1 - np.exp(-r_eval), np.exp(-r_eval)
    y_guess[2], y_guess[3] = 1 - np.exp(-r_eval), np.exp(-r_eval)
    y_guess[4], y_guess[5] = zeta_inf * (1 - np.exp(-r_eval ** 2)), zeta_inf * 2 * r_eval * np.exp(-r_eval ** 2)

    print(">>> 正在求解  物理背景场...")
    sol = solve_bvp(fun, bc, r_eval, y_guess, max_nodes=50000, tol=1e-4)
    if not sol.success:
        print("BVP 求解失败")
        return None

    num_fdm = 1000
    r_max_fdm = 60.0
    dr = r_max_fdm / num_fdm
    r_uniform = np.linspace(0.5 * dr, r_max_fdm - 0.5 * dr, num_fdm)
    r_plus = r_uniform + 0.5 * dr
    r_minus = r_uniform - 0.5 * dr

    y_grid = sol.sol(r_uniform)
    f1, df1, f2, df2, zeta, dzeta = y_grid
    f_v2 = cb ** 2 * f1 ** 2 + sb ** 2 * f2 ** 2

    main_diag = (r_plus + r_minus) / dr ** 2
    off_diag = -r_plus[:-1] / dr ** 2
    T_mat = sp.diags([off_diag, main_diag, off_diag], [-1, 0, 1])
    D_diag = 1.0 / np.sqrt(r_uniform)
    D_mat = sp.diags(D_diag)
    D_full = sp.block_diag([D_mat, D_mat, D_mat, D_mat], format='csr')
    Z = sp.csr_matrix((num_fdm, num_fdm))

    sW2_array = np.linspace(0.1, 1.0, 100)
    E_11_list, E_22_list, E_dn_list, E_dnw_list, E_all_list ,E_a_list= [], [], [], [], [],[]

    print(">>> 正在扫描参数，计算  各矩阵项本征值...")
    for sW2 in sW2_array:
        cW2 = 1.0 - sW2

        V_11 = (l_ang - g_Zp * (-1 / (N_v * (N_v - 1)) + 1 / (N_v - 1) * sW2) * zeta) ** 2 / r_uniform ** 2 + N_v / (
                N_v - 1) * cW2 * np.cos(mix) ** 2 * f1 \
               + b1 * np.cos(mix) ** 2 * (f1 ** 2 - 1) + b3 * (
                       np.cos(mix) ** 2 * (f1 ** 2 - 1) + np.sin(mix) ** 2 * (f2 ** 2 - 1)) + b4 * np.sin(
            mix) ** 2 * f2 ** 2

        V_22 = (l_ang - g_Zp * (-1 / (N_v * (N_v - 1)) + 1 / (N_v - 1) * sW2) * zeta) ** 2 / r_uniform ** 2 + N_v / (
                N_v - 1) * cW2 * np.sin(mix) ** 2 * f2 \
               + b2 * np.sin(mix) ** 2 * (f2 ** 2 - 1) + b3 * (
                       np.cos(mix) ** 2 * (f1 ** 2 - 1) + np.sin(mix) ** 2 * (f2 ** 2 - 1)) + b4 * np.cos(
            mix) ** 2 * f1 ** 2
        V_dn = (1 / (N_v - 1) * g_Zp * cW2 * zeta) ** 2 / r_uniform ** 2 + N_v / (N_v - 1) * cW2 * f_v2 + 2 / (
                    N_v - 1) * g_Zp * cW2 * dzeta / r_uniform
        V_dnw = (1 / (N_v - 1) * g_Zp * cW2 * zeta) ** 2 / r_uniform ** 2 + N_v / (N_v - 1) * cW2 * f_v2
        V_44 = (2.0 + g_Zp / (N_v - 1) * cW2 * zeta) ** 2 / r_uniform ** 2 - 2.0 / (
                    N_v - 1) * g_Zp * cW2 * dzeta / r_uniform + N_v / (N_v - 1) * cW2 * f_v2

        A_11 = T_mat + sp.diags(r_uniform * V_11)
        A_22 = T_mat + sp.diags(r_uniform * V_22)
        A_dn = T_mat + sp.diags(r_uniform * V_dn)
        A_dnw = T_mat + sp.diags(r_uniform * V_dnw)
        A_44 = T_mat + sp.diags(r_uniform * V_44)

        B_12 = (-b4 * f1 * f2 + b5 * (f1 * f2 - 1.0) + N_v / (N_v - 1) * cW2 * f1 * f2) * np.sin(mix) * np.cos(mix)
        B_f1_up = np.sqrt(2.0 * N_v / (N_v - 1)) * np.sqrt(cW2) * np.cos(mix) * (
                    df1 + 1.0 / r_uniform * (f1 * (1.0 + g_Zp / N_v * zeta)))
        B_f1_dn = np.sqrt(2.0 * N_v / (N_v - 1)) * np.sqrt(cW2) * np.cos(mix) * (
                    -df1 + 1.0 / r_uniform * (f1 * (1.0 + g_Zp / N_v * zeta)))
        B_f2_up = np.sqrt(2.0 * N_v / (N_v - 1)) * np.sqrt(cW2) * np.sin(mix) * (
                    df2 + 1.0 / r_uniform * (f2 * (1.0 + g_Zp / N_v * zeta)))
        B_f2_dn = np.sqrt(2.0 * N_v / (N_v - 1)) * np.sqrt(cW2) * np.sin(mix) * (
                    -df2 + 1.0 / r_uniform * (f2 * (1.0 + g_Zp / N_v * zeta)))

        A12_mat = sp.diags(r_uniform * B_12)
        A13_mat = sp.diags(r_uniform * B_f1_up)
        A14_mat = sp.diags(r_uniform * B_f1_dn)
        A23_mat = sp.diags(r_uniform * B_f2_up)
        A24_mat = sp.diags(r_uniform * B_f2_dn)
        A_a = sp.bmat([
            [A_11, Z, A13_mat, A14_mat],
            [Z, A_22, A23_mat, A24_mat],
            [A13_mat, A23_mat, A_dn, Z],
            [A14_mat, A24_mat, Z, A_44]
        ], format='csr')
        A_all = sp.bmat([
            [A_11, A12_mat, A13_mat, A14_mat],
            [A12_mat, A_22, A23_mat, A24_mat],
            [A13_mat, A23_mat, A_dn, Z],
            [A14_mat, A24_mat, Z, A_44]
        ], format='csr')

        A_11_prime = D_mat.dot(A_11).dot(D_mat)
        A_dn_prime = D_mat.dot(A_dn).dot(D_mat)
        A_22_prime = D_mat.dot(A_22).dot(D_mat)
        A_dnw_prime = D_mat.dot(A_dnw).dot(D_mat)
        A_all_prime = D_full.dot(A_all).dot(D_full)
        A_a_prime = D_full.dot(A_a).dot(D_full)

        try:
            val_11, _ = eigsh(A_11_prime, k=1, which='SA')
            val_dn, _ = eigsh(A_dn_prime, k=1, which='SA')
            val_22, _ = eigsh(A_22_prime, k=1, which='SA')
            val_dnw, _ = eigsh(A_dnw_prime, k=1, which='SA')
            val_all, _ = eigsh(A_all_prime, k=1, which='SA')
            val_a, _ = eigsh(A_a_prime, k=1, which='SA')
            E_11_list.append(val_11[0])
            E_dn_list.append(val_dn[0])
            E_22_list.append(val_22[0])
            E_dnw_list.append(val_dnw[0])
            E_all_list.append(val_all[0])
            E_a_list.append(val_a[0])
        except:
            E_11_list.append(np.nan)
            E_dn_list.append(np.nan)
            E_22_list.append(np.nan)
            E_dnw_list.append(np.nan)
            E_all_list.append(np.nan)
            E_a_list.append(np.nan)

    return sW2_array, E_11_list, E_22_list, E_dn_list, E_dnw_list, E_all_list,E_a_list


# ==========================================
# 3. 画图区
# ==========================================
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

if __name__ == "__main__":
    sW2_array, E_11, E_22, E_dn, E_dnw, E_all, E_a = get_1d_eigenvalues()
    X, Y, reg_none, reg_D12, reg_B, reg_all_2d, x_name, y_name = run_scan()

    color_B = '#F7E05E'
    color_all = '#D64045'
    label_map = {"beta1": r'$\beta_1$', "beta2": r'$\beta_2$', "beta3": r'$\beta_3$',
                 "beta5": r'$\beta_5$', "g_Z": r'$g_{Z}$', "sW2": r'$s^2_{\vartheta_S}$',
                 "lam": r'$\lambda_1=\lambda_2$'}
    #在此处修改横纵轴名称
    x_label = label_map.get(x_name, x_name)
    y_label = label_map.get(y_name, y_name)
    fig_size = (10, 8)

    layout_params = dict(left=0.12, right=0.95, top=0.95, bottom=0.22)

    # ==========================================
    # 第一个独立图 (Eigenvalue Plot)
    # ==========================================
    fig1 = plt.figure(figsize=fig_size)
    ax1 = fig1.add_subplot(111)

    line1, = ax1.plot(sW2_array, E_11, linestyle='--',color=(0, 1, 0), linewidth=2.5, label=r'Eigenvalue of $\mathcal{D}_{11}(\mathcal{D}_{22})$')
    line3, = ax1.plot(sW2_array, E_dn, linestyle='--',color=(0, 0, 1) ,linewidth=2.5, label=r'Eigenvalue of $\mathcal{D}_{\uparrow}$')
    line4, = ax1.plot(sW2_array, E_dnw, linestyle='--', color=(0.5, 0, 0.5),linewidth=2.5,
                      label=r'Eigenvalue of $\mathcal{D}_{\uparrow}$ without spin term')

    line5, = ax1.plot(sW2_array, E_a, color=color_B, linewidth=2.5,
                      label=r'Eigenvalue of both diagonal and $\mathcal{B}_{\uparrow, \downarrow}$ terms')
    line6, = ax1.plot(sW2_array, E_all, color=color_all, linewidth=2.5, label=r'Eigenvalue of Full Matrix')

    ax1.axhline(0, color='grey', linestyle='--', linewidth=2)
    ax1.set_xlim(0.1, 1.0)
    ax1.set_ylim(-0.2, 0.8)
    ax1.set_xlabel(x_label, fontsize=18)
    ax1.set_ylabel(r'$\omega^2$', fontsize=18)
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.tick_params(labelsize=16)

    ax1.legend(handles=[line1,line3, line4, line5, line6],
               loc='upper center', bbox_to_anchor=(0.5, -0.15),
               ncol=2, fontsize=12, frameon=False)

    fig1.subplots_adjust(**layout_params)
    plt.show()

    # ==========================================
    # 第二个独立图 (stable region Plot)
    # ==========================================
    fig2 = plt.figure(figsize=fig_size)
    ax2 = fig2.add_subplot(111)

    y_min, y_max = CONFIG["scan_y_range"]

    if np.sum(reg_B) > 0:
        ax2.contourf(X, Y, reg_B, levels=[0.5, 1.5], colors=[color_B])
        ax2.contour(X, Y, reg_B, levels=[0.5], colors=['black'], linestyles=['solid'], linewidths=1.5)

    if np.sum(reg_all_2d) > 0:
        ax2.contourf(X, Y, reg_all_2d, levels=[0.5, 1.5], colors=[color_all])
        ax2.contour(X, Y, reg_all_2d, levels=[0.5], colors=['black'], linestyles=['solid'], linewidths=1.5)

    ax2.set_xlabel(x_label, fontsize=18)
    ax2.set_ylabel(y_label, fontsize=18)
    ax2.set_xlim(0.1, 1.0)
    ax2.set_ylim(y_min, y_max)
    ax2.grid(True, linestyle='--', alpha=0.6)
    ax2.tick_params(labelsize=16)

    patch_B = mpatches.Patch(color=color_B, label=r'Diagonal and $\mathcal{B}_{\uparrow, \downarrow}$ terms')
    patch_all = mpatches.Patch(color=color_all, label='Full Matrix')

    ax2.legend(handles=[patch_B, patch_all],
               loc='upper center', bbox_to_anchor=(0.5, -0.15),
               ncol=2, fontsize=14, frameon=False)

    fig2.subplots_adjust(**layout_params)
    plt.show()