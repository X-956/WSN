# ============================================================
#  实验四：随机 WSN 连通性与覆盖率分析（重构版）
#  所有关键参数集中在 PARAM 中，只需改一处
# ============================================================

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from mpl_toolkits.mplot3d import Axes3D  # 用于3D曲面图，虽然名字没直接用到

# ----------- 中文字体（可按自己电脑情况调整）-----------
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun']
matplotlib.rcParams['axes.unicode_minus'] = False

# ============================================================
#                 全局参数（只改这里）
# ============================================================
PARAM = {
    "node_num": 45,          # COMPOW / 覆盖率部分的节点数
    "coverage_N": 120,       # 覆盖率网格 N（N×N）
    "compow_r_min": 0.001,   # COMPOW 搜索最小半径
    "compow_r_max": 0.7,     # COMPOW 搜索最大半径
    "compow_dr": 0.002,      # COMPOW 搜索步长
    "trials_task1": 150,     # 任务1：蒙特卡洛试验次数（3D 面要算很多点，别太大）
    "seed_global": None,     # 全局随机种子（可填整数保证可复现）
}

# ============================================================
#                 1.  网络基础函数
# ============================================================

def gen_random_nodes(n, rng=None, seed=None):
    """
    生成 n 个随机节点，均匀分布在 [0,1]×[0,1]。
    优先使用传入的 rng；如果没有 rng，则用 seed 新建一个。
    """
    if rng is None:
        rng = np.random.default_rng(seed)
    return rng.random((n, 2))


def build_adj_matrix(points, r):
    """
    根据通信半径 r 构建邻接矩阵（无向图）。
    points: (n,2) 的坐标数组
    r: 通信半径
    返回: bool 型 (n,n) 矩阵，adj[i,j]=True 表示 i 与 j 之间有边
    """
    pts = np.asarray(points)
    diff = pts[:, None, :] - pts[None, :, :]
    dist2 = np.sum(diff ** 2, axis=-1)
    adj = dist2 <= (r ** 2)
    np.fill_diagonal(adj, False)
    return adj


def is_connected(adj):
    """
    使用 BFS 检查无向图是否连通。
    adj: bool 型邻接矩阵
    返回: True 表示所有节点属于同一连通分量。
    """
    n = adj.shape[0]
    if n == 0:
        return True
    visited = np.zeros(n, dtype=bool)
    stack = [0]
    visited[0] = True
    while stack:
        u = stack.pop()
        for v in np.where(adj[u])[0]:
            if not visited[v]:
                visited[v] = True
                stack.append(v)
    return visited.all()


def monte_carlo_pconn(n, r, trials=100, rng=None):
    """
    蒙特卡洛估计在给定 (n, r) 下的连通概率 P_conn。
    n: 节点数
    r: 通信半径
    trials: 随机试验次数
    rng: 可选的随机数生成器
    """
    if rng is None:
        rng = np.random.default_rng()
    cnt = 0
    for _ in range(trials):
        pts = rng.random((n, 2))
        adj = build_adj_matrix(pts, r)
        if is_connected(adj):
            cnt += 1
    return cnt / trials


# ============================================================
#    2. P_conn(n,r) 双变量 S 型曲面
# ============================================================

def plot_pconn_surface(ns, rs, trials=100, seed=None, save="fig_pconn_surface.png"):
    """
    扫描 (n, r) 网格，计算 P_conn(n,r)，绘制三维曲面。
    ns: 一维数组，节点数取值
    rs: 一维数组，半径取值
    """
    rng = np.random.default_rng(seed)

    Ns, Rs = np.meshgrid(ns, rs)   # X 轴: n, Y 轴: r
    Z = np.zeros_like(Ns, dtype=float)

    for i in range(len(rs)):
        for j in range(len(ns)):
            n_val = int(ns[j])
            r_val = float(rs[i])
            Z[i, j] = monte_carlo_pconn(n_val, r_val, trials=trials, rng=rng)

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")

    surf = ax.plot_surface(
        Ns, Rs, Z,
        cmap="viridis",
        edgecolor="k",   # 加一点网格线，层次感更强
        linewidth=0.3,
        alpha=0.9
    )

    ax.set_xlabel("节点数 n")
    ax.set_ylabel("通信半径 r")
    ax.set_zlabel("连通概率 P_conn(n, r)")

    ax.set_title("随机 WSN 连通概率 P_conn(n, r) 的 S 型曲面")

    # 调整视角：俯一点、斜一点，更容易看出 S 型“墙”
    ax.view_init(elev=35, azim=-135)

    fig.colorbar(surf, shrink=0.6, aspect=10, label="P_conn")
    plt.tight_layout()
    plt.savefig(save, dpi=300)
    plt.close(fig)

def plot_pconn_heatmap(ns, rs, trials=100, seed=None, save="fig_pconn_heatmap.png"):
    """
    俯视图：P_conn(n,r) 的热力图 + 等高线。
    横轴 n，纵轴 r，颜色表示 P_conn。
    """
    rng = np.random.default_rng(seed)

    Ns, Rs = np.meshgrid(ns, rs)
    Z = np.zeros_like(Ns, dtype=float)

    for i in range(len(rs)):
        for j in range(len(ns)):
            n_val = int(ns[j])
            r_val = float(rs[i])
            Z[i, j] = monte_carlo_pconn(n_val, r_val, trials=trials, rng=rng)

    plt.figure(figsize=(8, 6))

    # 热力图
    im = plt.imshow(
        Z,
        origin="lower",
        extent=[ns[0], ns[-1], rs[0], rs[-1]],
        aspect="auto",
        cmap="viridis",
        vmin=0.0,
        vmax=1.0
    )

    # 等高线（比如 0.2, 0.5, 0.8）
    levels = [0.2, 0.5, 0.8]
    cs = plt.contour(
        Ns, Rs, Z,
        levels=levels,
        colors="white",
        linewidths=1.0
    )
    plt.clabel(cs, inline=True, fontsize=9, fmt="%.1f")

    plt.xlabel("节点数 n")
    plt.ylabel("通信半径 r")
    plt.title("随机 WSN 连通概率 P_conn(n, r) 的热力图")

    cbar = plt.colorbar(im)
    cbar.set_label("P_conn")

    plt.tight_layout()
    plt.savefig(save, dpi=300)
    plt.close()


# ============================================================
#         4.  COMPOW：最小连通半径 + 覆盖图（图 6）
# ============================================================

def find_compow_radius(points, r_min, r_max, dr):
    """
    在给定节点位置 points 上，从 r_min 开始逐步增加，
    查找第一个使网络连通的通信半径 r*（COMPOW）。
    """
    r = r_min
    while r <= r_max:
        adj = build_adj_matrix(points, r)
        if is_connected(adj):
            return r
        r += dr
    return None  # 在 r_max 范围内仍不连通


def compute_coverage(points, r, N):
    """
    在给定节点位置 points 和感知半径 r 下，计算覆盖率。
    将单位正方形划分为 N×N 网格，以网格中心点是否被覆盖来统计覆盖率。
    返回:
        covered: bool 矩阵 (N,N)，True 表示该格子被覆盖
        cov_ratio: 覆盖率（0~1）
    """
    pts = np.asarray(points)
    xs = np.linspace(0, 1, N, endpoint=False) + 0.5 / N
    ys = np.linspace(0, 1, N, endpoint=False) + 0.5 / N
    grid_x, grid_y = np.meshgrid(xs, ys)

    covered = np.zeros((N, N), dtype=bool)
    for i in range(N):
        for j in range(N):
            d2 = np.sum((pts - np.array([grid_x[i, j], grid_y[i, j]])) ** 2, axis=1)
            if np.any(d2 <= r ** 2):
                covered[i, j] = True

    cov_ratio = covered.sum() / (N * N)
    return covered, cov_ratio


def plot_network_pdfstyle(points, r, save="fig6_topology.png"):
    """
    绘制 COMPOW 下的网络拓扑图：节点 + 边。
    """
    pts = np.asarray(points)
    adj = build_adj_matrix(pts, r)

    plt.figure(figsize=(6, 6))

    # 蓝色连线
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            if adj[i, j]:
                plt.plot(
                    [pts[i, 0], pts[j, 0]],
                    [pts[i, 1], pts[j, 1]],
                    color="blue",
                    linewidth=1.5,
                    alpha=0.6
                )

    # 黑色节点（白边）
    plt.scatter(
        pts[:, 0], pts[:, 1],
        s=40,
        c="black",
        edgecolors="white",
        linewidth=0.8
    )

    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.gca().set_aspect("equal", "box")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.tight_layout()
    plt.savefig(save, dpi=300)


def plot_coverage_pdfstyle(points, covered, save="fig6_coverage.png"):
    """
    绘制覆盖率图：被覆盖的网格用蓝色阴影，节点用红色星号。
    即使全覆盖（全 1），也强制用 [0,1] 的颜色范围，这样 1 会是最深蓝。
    """
    pts = np.asarray(points)

    # 转成 0/1 整型，方便控制 vmin/vmax
    data = covered.astype(int)

    plt.figure(figsize=(6, 6))

    plt.imshow(
        data,
        origin="lower",
        extent=[0, 1, 0, 1],
        cmap="Blues",
        vmin=0,    # 强制 0 -> colormap 的最浅色
        vmax=1     # 强制 1 -> colormap 的最深色
    )

    # 红色星号表示节点
    plt.scatter(
        pts[:, 0], pts[:, 1],
        s=60,
        marker="*",
        color="red"
    )

    plt.xlabel("X")
    plt.ylabel("Y")
    plt.tight_layout()
    plt.savefig(save, dpi=300)
    plt.close()



# ============================================================
#                        5. 主程序
# ============================================================

def main():
    print("=== 实验四：随机 WSN 连通性与覆盖率仿真开始 ===")

    # -------- P_conn(n,r) 三维 S 型曲面 --------
    ns_surface = np.arange(5, 101, 5)            # n=5,10,...,100
    rs_surface = np.linspace(0.1, 0.5, 15)      # r 从 0.05 到 0.6
    # plot_pconn_surface(
    #     ns_surface,
    #     rs_surface,
    #     trials=PARAM["trials_task1"],
    #     seed=PARAM["seed_global"],
    #     save="fig_pconn_surface.png"
    # )
    # print("P_conn(n,r) 三维曲面图已生成：fig_pconn_surface.png")
    #
    # plot_pconn_heatmap(
    #     ns_surface,
    #     rs_surface,
    #     trials=PARAM["trials_task1"],
    #     seed=PARAM["seed_global"],
    #     save="fig_pconn_heatmap.png"
    # )
    # print("P_conn(n,r) 热力图已生成：fig_pconn_heatmap.png")

    # ---------------- 图 6：COMPOW + 覆盖率 ----------------
    rng_nodes = np.random.default_rng(PARAM["seed_global"])
    points = gen_random_nodes(PARAM["node_num"], rng=rng_nodes)

    r_star = find_compow_radius(
        points,
        PARAM["compow_r_min"],
        PARAM["compow_r_max"],
        PARAM["compow_dr"]
    )
    if r_star is None:
        print("警告：在给定 r 范围内网络始终不连通，请适当增大 compow_r_max。")
        return

    print(f"最小连通半径 r* = {r_star:.4f}, 对应发射功率 P ∝ r*^2 = {r_star**2:.4f}")

    plot_network_pdfstyle(points, r_star, save="fig6_topology.png")
    print("图 6 拓扑图已生成：fig6_topology.png")

    covered, cov_ratio = compute_coverage(points, r_star, N=PARAM["coverage_N"])
    print(f"在 r* 下的覆盖率 = {cov_ratio*100:.2f}%")

    plot_coverage_pdfstyle(points, covered, save="fig6_coverage.png")
    print("图 6 覆盖率图已生成：fig6_coverage.png")

    print("=== 实验四：全部图像已生成 ===")


if __name__ == "__main__":
    main()
