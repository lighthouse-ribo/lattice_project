import numpy as np
import math
from scipy.interpolate import CubicSpline
from config import LatticeConfig

# ================= 向量化数学工具 (强化对齐版) =================

def calc_quintic_coeffs_vectorized(xs, vxs, axs, xe, vxe, axe, T):
    """一比一复刻五次多项式，强制使用 np.full_like 确保维度始终与采样网格 T 对齐"""
    T = np.atleast_1d(T)
    T2, T3, T4, T5 = T**2, T**3, T**4, T**5
    
    # 强制将起点状态广播至与 T 相同的长度，防止 size 1 导致的 IndexError
    a0 = np.full_like(T, xs)
    a1 = np.full_like(T, vxs)
    a2 = np.full_like(T, axs / 2.0)
    
    h = xe - a0 - a1*T - a2*T2
    v = vxe - a1 - 2*a2*T
    a = axe - 2*a2
    
    inv_T3 = 1.0 / (T3 + 1e-6)
    inv_T4 = 1.0 / (T4 + 1e-6)
    inv_T5 = 1.0 / (T5 + 1e-6)

    a3 = (10 * h - 4 * v * T + 0.5 * a * T2) * inv_T3
    a4 = (-15 * h + 7 * v * T - a * T2) * inv_T4
    a5 = (6 * h - 3 * v * T + 0.5 * a * T2) * inv_T5
    
    return a0, a1, a2, a3, a4, a5

def calc_quartic_coeffs_vectorized(xs, vxs, axs, vxe, axe, T):
    """一比一复刻四次多项式，强制维度对齐"""
    T = np.atleast_1d(T)
    T2, T3, T4 = T**2, T**3, T**4
    
    a0 = np.full_like(T, xs)
    a1 = np.full_like(T, vxs)
    a2 = np.full_like(T, axs / 2.0)
    
    b1 = vxe - a1 - 2*a2*T
    b2 = axe - 2*a2
    
    a3 = (b1 * 12 * T2 - b2 * 4 * T3) / (12 * T4 + 1e-6)
    a4 = (-b1 * 6 * T + b2 * 3 * T2) / (12 * T4 + 1e-6)
    
    return a0, a1, a2, a3, a4

class Trajectory:
    def __init__(self):
        self.t=self.s=self.s_d=self.s_dd=self.d=self.d_d=self.d_dd=self.d_ddd=self.x=self.y=self.yaw=self.c=[]
        self.cost = 0.0

class ImprovedLatticePlanner:
    def __init__(self, config=None):
        self.cfg = config if config else LatticeConfig()

    def plan(self, grid_map, obs_dist, start_state, ref_path_points, resolution=1.0, prev_frenet_state=None):
        if len(ref_path_points) < 3: return None
        
        rx, ry = zip(*ref_path_points)
        rs = np.concatenate(([0], np.cumsum(np.hypot(np.diff(rx), np.diff(ry)))))
        csp = CubicSpline(rs, np.column_stack([rx, ry]), axis=0)

        # 完美拼接逻辑：如果是闭环仿真，直接继承上一帧状态
        s0, d0, d_d0, d_dd0, s_d0, s_dd0 = self._cartesian_to_frenet_improved(start_state, csp, rs, prev_frenet_state)

        # 采样生成
        d_samples = np.arange(-self.cfg.d_road_w, self.cfg.d_road_w + 1e-5, self.cfg.sample_d_step)
        t_samples = np.arange(self.cfg.time_min, self.cfg.time_max + 1e-5, self.cfg.time_step)
        v_samples = np.array([self.cfg.target_speed, self.cfg.target_speed * 0.5, 0.0])
        
        T_grid, V_grid, D_grid = np.meshgrid(t_samples, v_samples, d_samples, indexing='ij')
        T_flat, V_flat, D_flat = T_grid.ravel(), V_grid.ravel(), D_grid.ravel()
        
        # 计算系数
        sa = calc_quartic_coeffs_vectorized(s0, s_d0, s_dd0, V_flat, 0.0, T_flat)
        da = calc_quintic_coeffs_vectorized(d0, d_d0, d_dd0, D_flat, 0.0, 0.0, T_flat)
        
        # 预筛选 Cost
        costs = self.cfg.w_lat_diff * D_flat**2 + \
                self.cfg.w_efficiency * (self.cfg.target_speed - V_flat)**2 + \
                self.cfg.w_time * (1.0 / (T_flat + 0.1))
        
        # 详细筛选循环
        for limits in [{'c': 1.0, 'a': 1.0}, {'c': 2.0, 'a': 1.5}, {'c': 5.0, 'a': 2.0}]:
            valid_paths = []
            sorted_idx = np.argsort(costs)
            
            for idx in sorted_idx[:self.cfg.max_candidates]:
                # 明确提取每一项系数，防止 subscriptable 错误
                c_sa = [arr[idx] for arr in sa]
                c_da = [arr[idx] for arr in da]
                
                t = np.arange(0.0, T_flat[idx], 0.1)
                if len(t) < 2: continue
                
                # 计算 s 方向状态
                s_dd = 2*c_sa[2] + 6*c_sa[3]*t + 12*c_sa[4]*t**2
                if np.max(np.abs(s_dd)) > self.cfg.max_accel * limits['a']: continue
                
                p = Trajectory()
                p.t, p.s = t, c_sa[0] + c_sa[1]*t + c_sa[2]*t**2 + c_sa[3]*t**3 + c_sa[4]*t**4
                p.s_d, p.s_dd = c_sa[1] + 2*c_sa[2]*t + 3*c_sa[3]*t**2 + 4*c_sa[4]*t**3, s_dd
                
                # 计算 d 方向状态
                p.d = c_da[0] + c_da[1]*t + c_da[2]*t**2 + c_da[3]*t**3 + c_da[4]*t**4 + c_da[5]*t**5
                p.d_d = c_da[1] + 2*c_da[2]*t + 3*c_da[3]*t**2 + 4*c_da[4]*t**3 + 5*c_da[5]*t**4
                p.d_dd = 2*c_da[2] + 6*c_da[3]*t + 12*c_da[4]*t**2 + 20*c_da[5]*t**3
                p.d_ddd = 6*c_da[3] + 24*c_da[4]*t + 60*c_da[5]*t**2
                
                self._f2c(p, csp)
                if np.max(np.abs(p.c)) > self.cfg.max_curvature * limits['c']: continue
                
                is_coll, risk = self._check(p, grid_map, obs_dist, resolution)
                if not is_coll:
                    # 计算最终 Cost
                    p.cost = self.cfg.w_collision * risk + \
                             self.cfg.w_smoothness * (np.sum(p.d_ddd**2) + np.sum(p.s_dd**2)) + \
                             self.cfg.w_efficiency * np.sum((self.cfg.target_speed - p.s_d)**2) + \
                             self.cfg.w_lat_diff * np.sum(p.d**2)
                    valid_paths.append(p)
            
            if valid_paths:
                return min(valid_paths, key=lambda x: x.cost)
        return None

    def _check(self, p, grid, dist_m, res):
        """碰撞检测：一比一复刻原始车宽逻辑"""
        rows, cols = grid.shape
        x_np, y_np = np.array(p.x), np.array(p.y)
        ix = (x_np / res).astype(int)
        iy = ((y_np + (rows * res / 2.0)) / res).astype(int)
        
        if not np.all((ix >= 0) & (ix < cols) & (iy >= 0) & (iy < rows)): return True, 0.0
        dists = dist_m[iy, ix] * res
        if np.any(dists < (self.cfg.width / 2.0) - 0.02): return True, 0.0
        
        risk = np.sum(1.0 / (dists[dists < 1.0]**2 + 0.1)) if np.any(dists < 1.0) else 0.0
        return False, risk
    
    def _calculate_exact_cost(self, path, safe_cost, dyn_risk_cost):
        """
        [工程级加固] 精确代价函数：
        将速度代价从“平方项惩罚”优化为“线性项惩罚”，以符合工程实际逻辑。
        
        参数:
            path: 待评估的轨迹对象
            safe_cost: 静态风险/碰撞代价
            dyn_risk_cost: 动态障碍物风险代价
        """
        # 1. 平滑度代价 (Jerk Cost)
        # 惩罚横向和纵向的剧烈加速度变化，保证行驶舒适性
        j_smooth = np.sum(np.array(path.d_ddd)**2) + np.sum(np.array(path.s_dd)**2)
        
        # 2. 效率代价 (Efficiency Cost) - 核心修改点
        # 将 np.sum((target - v)**2) 改为线性绝对值惩罚 np.abs(target - v)
        # 这样车辆在弯道或复杂路段会自然地顺应环境减速，而不会因为偏离目标速而被代价函数判定为“极差”
        j_eff = np.sum(np.abs(self.cfg.target_speed - np.array(path.s_d)))
        
        # 3. 横向偏移代价 (Lateral Offset Cost)
        # 惩罚偏离全局参考线的行为，引导车辆回归中心线
        j_lat = np.sum(np.array(path.d)**2)
        
        # 4. 综合加权计算
        # 使用 config.py 中预设的权重进行加权求和
        return (self.cfg.w_collision * safe_cost + 
                self.cfg.w_dynamic_risk * dyn_risk_cost + 
                self.cfg.w_smoothness * j_smooth + 
                self.cfg.w_efficiency * j_eff + 
                self.cfg.w_lat_diff * j_lat)

    def _f2c(self, p, csp):
        """坐标转换 F2C：确保曲率计算稳定"""
        s_c = np.clip(p.s, csp.x[0], csp.x[-1])
        pos, der = csp(s_c), csp(s_c, 1)
        ref_yaw = np.arctan2(der[:, 1], der[:, 0])
        p.x = (pos[:, 0] - p.d * np.sin(ref_yaw)).tolist()
        p.y = (pos[:, 1] + p.d * np.cos(ref_yaw)).tolist()
        
        dx, dy = np.diff(p.x), np.diff(p.y)
        if len(dx) == 0:
            p.yaw, p.c = [0.0], [0.0]
            return
        yaws = np.arctan2(dy, dx)
        p.yaw = np.append(yaws, yaws[-1]).tolist()
        dyaw = (np.diff(p.yaw) + np.pi) % (2 * np.pi) - np.pi
        p.c = np.append(dyaw / (np.hypot(dx, dy) + 1e-6), 0.0).tolist()

    def _cartesian_to_frenet_improved(self, state, csp, rs, prev):
        """完美拼接模式逻辑"""
        if prev is not None:
            return prev['s'], prev['d'], prev['d_d'], prev['d_dd'], prev['s_d'], prev['s_dd']
        
        p_xy = csp(rs)
        m = np.argmin(np.hypot(p_xy[:,0] - state['x'], p_xy[:,1] - state['y']))
        s = rs[m]
        for _ in range(3):
            pr, dr = csp(s), csp(s, 1)
            norm = math.hypot(dr[0], dr[1])
            if norm < 1e-6: break
            s = max(rs[0], min(rs[-1], s + ((state['x']-pr[0])*dr[0]/norm + (state['y']-pr[1])*dr[1]/norm)))
        
        pr, dr, d2r = csp(s), csp(s, 1), csp(s, 2)
        norm_sq = dr[0]**2 + dr[1]**2
        kr = (dr[0]*d2r[1] - dr[1]*d2r[0]) / (norm_sq**1.5 + 1e-6)
        yr = math.atan2(dr[1], dr[0])
        d = (state['x']-pr[0])*(-dr[1]/math.sqrt(norm_sq)) + (state['y']-pr[1])*(dr[0]/math.sqrt(norm_sq))
        dt = (state['yaw'] - yr + np.pi) % (2 * np.pi) - np.pi
        return s, d, state['v']*math.sin(dt), (state['v']**2)*(state.get('k',0.0)-kr), state['v']*math.cos(dt), state['a']
    
    # [一比一复刻原始逻辑] 增加自适应采样策略
    def _calculate_density_factor(self, grid_map, state, R, resolution=1.0):
        rows, cols = grid_map.shape
        r_grid = int(R / resolution)
        gr, gc = int((state['y'] + (rows*resolution/2.0))/resolution), int(state['x']/resolution)
        
        r_start, r_end = max(0, gr-r_grid), min(rows, gr+r_grid)
        c_start, c_end = max(0, gc-r_grid), min(cols, gc+r_grid)
        
        region = grid_map[r_start:r_end, c_start:c_end]
        if region.size == 0: return 0.0
        return np.sum(region) / region.size

    def _adaptive_sampling_strategy(self, rho):
        # 密度越高，采样越密（复刻原始代码逻辑）
        if rho <= 0.3: return self.cfg.sample_d_step, 0.8
        elif rho <= 0.6: return self.cfg.sample_d_step * 0.8, 0.5
        else: return self.cfg.sample_d_step * 0.5, 0.3