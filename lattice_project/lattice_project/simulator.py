import time
import math
from lattice_planner import ImprovedLatticePlanner

class ClosedLoopSimulator:
    def __init__(self, planner): self.planner = planner
    
    def run(self, grid, dist_m, start, goal, ref, res=1.0):
        curr = start.copy()
        curr.setdefault('k', 0.0)
        h = {'x':[curr['x']], 'y':[curr['y']], 'v':[curr['v']], 'c':[curr['k']], 's':[0.0], 't':[]}
        st, pf = 0.0, None # pf 即 prev_frenet_state
        
        for i in range(300):
            if math.hypot(curr['x']-goal[0], curr['y']-goal[1]) < 0.3: break
            
            ts = time.time()
            # [关键修复] 必须显式传入 pf (prev_frenet_state)
            path = self.planner.plan(grid, dist_m, curr, ref, resolution=res, prev_frenet_state=pf)
            h['t'].append((time.time()-ts)*1000)
            
            if not path: break
            
            px, py = curr['x'], curr['y']
            # 取 index=1 的点模拟 0.1s 后的状态
            idx = 1
            curr.update({
                'x': path.x[idx], 'y': path.y[idx], 'v': path.s_d[idx],
                'yaw': path.yaw[idx], 'a': path.s_dd[idx], 'k': path.c[idx]
            })
            
            # [关键修复] 一比一复刻原始状态捕获逻辑，用于下一帧完美拼接
            pf = {
                's': path.s[idx], 's_d': path.s_d[idx], 's_dd': path.s_dd[idx],
                'd': path.d[idx], 'd_d': path.d_d[idx], 'd_dd': path.d_dd[idx]
            }
            
            st += math.hypot(curr['x']-px, curr['y']-py)
            for k, v in zip(['x','y','v','s','c'], [curr['x'],curr['y'],curr['v'],st,curr['k']]): 
                h[k].append(v)
        return h