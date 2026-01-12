import numpy as np
import matplotlib.pyplot as plt
import time
from scipy.ndimage import distance_transform_edt

# 导入工程模块
from config import GlobalConfig, LatticeConfig
from utils import b_spline_smooth, optimize_with_safety, fix_sharp_turns, calc_reference_analysis
from planner_a_star import EnhancedAStar
from lattice_planner import ImprovedLatticePlanner
from simulator import ClosedLoopSimulator

def create_map(l=180, w=20, res=0.5):
    """
    创建自定义仿真地图
    l: 地图长度, w: 地图宽度, res: 栅格分辨率
    """
    rows = int(w / res)
    cols = int(l / res)
    grid = np.zeros((rows, cols))
    
    # 1. 绘制道路边界
    grid[0:2, :], grid[-2:, :] = 1.0, 1.0
    
    # 2. 放置障碍物坐标 (x, y)
    obstacles = [
        (35, 4), (35, -4), (38, 3), (38, -3), (40, 2), (40, -2),
        (60, 0), (60, 1.5), (60, -1.5), (55, 0), (55, -1),
        (65, 0), (65, 2), (65, -2)
    ]
    
    for ox, oy in obstacles:
        # 坐标转换：将世界坐标映射到栅格索引
        r, c = int((oy + 10) / res), int(ox / res)
        # 障碍物占用大小
        r_start, r_end = max(0, r - 1), min(rows, r + 1)
        c_start, c_end = max(0, c - 2), min(cols, c + 2)
        grid[r_start:r_end, c_start:c_end] = 1.0
        
    # 计算距离场（用于 A* 避障代价）
    dist_map = distance_transform_edt(1.0 - grid)
    return grid, dist_map, res

def main():
    # 1. 初始化配置与地图
    gc, lc = GlobalConfig(), LatticeConfig()
    grid, dist, res = create_map()
    
    # 定义起始点与目标点（世界坐标）
    start_w, goal_w = (30.0, 0.0), (80, 0.0)
    start_g = (int((start_w[1] + 10) / res), int(start_w[0] / res))
    goal_g = (int((goal_w[1] + 10) / res), int(goal_w[0] / res))
    
    # 2. 全局路径规划 (Enhanced A*)
    print("\n[Step 1] Running Enhanced A* Global Planner...")
    planner_as = EnhancedAStar(gc)
    path = planner_as.plan(grid, start_g, goal_g, dist)
    
    if len(path) == 0:
        print("❌ Error: Global path not found!")
        return
    print("✅ Global path found.")

    # 3. 路径后处理优化
    path = b_spline_smooth(path, gc.smoothingFactor)
    path = optimize_with_safety(path, grid, dist, gc.safetyMargin)
    path = fix_sharp_turns(path, gc.maxTurnAngle)
    
    # 将栅格路径转回世界坐标参考线 (x, y)
    ref = [[p[1] * res, p[0] * res - 10.0] for p in path]

    # --- 参考线外推逻辑 (防止末端规划失效) ---
    extension_dist = 5.0 
    if len(ref) >= 2:
        p1 = np.array(ref[-2])
        p2 = np.array(ref[-1])
        direction = (p2 - p1) / (np.linalg.norm(p2 - p1) + 1e-6)
        for d in np.arange(0.5, extension_dist + 0.5, 0.5):
            new_point = p2 + direction * d
            ref.append(new_point.tolist())

    # 计算参考线数据
    rs, rc = calc_reference_analysis(ref)

    # 4. 局部 Lattice 闭环仿真
    print("[Step 2] Running Lattice Closed-loop Simulation...")
    lc.width = 0.1 
    
    l_planner = ImprovedLatticePlanner(lc)
    sim = ClosedLoopSimulator(l_planner)
    
    # 设置仿真初始状态
    start_state = {'x': 30.0, 'y': 0.0, 'yaw': 0.0, 'v': 2.0, 'a': 0.0}
    hist = sim.run(grid, dist, start_state, [80.0, 0.0], ref, res)
    
    # 5. 可视化分析
    print("[Step 3] Plotting Analysis Results...")
    plt.figure(figsize=(15, 10))
    
    # 子图 1: 轨迹与障碍物地图
    plt.subplot(221)
    plt.imshow(1 - grid, cmap='gray', extent=[0, 180, -10, 10], origin='lower', alpha=0.8)
    plt.plot([p[0] for p in ref], [p[1] for p in ref], 'g--', label='Extended Global Ref')
    plt.plot(hist['x'], hist['y'], 'r-', linewidth=1.5, label='Actual Path')
    plt.scatter(80, 0, c='blue', marker='*', s=100, label='Goal')
    plt.title("1. Trajectory & Obstacle Map")
    plt.legend()
    plt.grid(True, alpha=0.3)

    # 子图 2: 曲率分析 (已删除参考线曲率显示)
    plt.subplot(222)
    # plt.plot(rs, rc, 'g--', alpha=0.6, label='Ref Curvature') # <--- 此行已注释/删除
    plt.plot(hist['s'], hist['c'], 'r-', label='Actual Curvature')
    plt.ylim(-0.6, 0.6)
    plt.title("2. Actual Curvature Profile (1/m)")
    plt.legend()
    plt.grid(True)

    # 子图 3: 速度曲线
    plt.subplot(223)
    plt.plot(hist['v'], 'b-', linewidth=1.5)
    plt.ylabel('Speed (m/s)')
    plt.xlabel('Simulation Steps')
    plt.title("3. Speed Profile")
    plt.grid(True)

    # 子图 4: 计算耗时
    plt.subplot(224)
    plt.plot(hist['t'], 'm-', linewidth=1.2)
    plt.ylabel('Computation Time (ms)')
    plt.xlabel('Simulation Steps')
    plt.title("4. Planner Time Per Step")
    plt.grid(True)

    plt.tight_layout()
    print("🎉 Simulation finished successfully.")
    plt.show()

if __name__ == "__main__":
    main()