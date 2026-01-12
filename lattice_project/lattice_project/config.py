import numpy as np

class GlobalConfig:
    def __init__(self):
        # A* 路径规划与转向成本参数
        self.dynamicTurnCost = True
        self.safetyMargin = 2.5
        self.turnCostWeight = 2.0
        self.minTurnAngle = 13
        self.maxTurnAngle = 50
        
        # 平滑处理参数
        self.useBSplineSmoothing = True
        self.smoothingFactor = 10

class LatticeConfig:
    def __init__(self):
        # --- 车辆参数 ---
        self.width = 0.1           # 极窄车宽（匹配 verify_lattice.py 中的设定）
        self.length = 4.0          
        self.max_speed = 8.0      
        self.max_accel = 1.5       
        self.max_curvature = 0.5   
        
        # --- 采样参数 ---
        self.target_speed = 3.5    
        self.time_min = 1.0        
        self.time_max = 2.0        
        self.time_step = 0.5       
        self.d_road_w = 6.0        
        
        # --- 自适应采样 ---
        self.sample_s_step = 0.5   
        self.sample_d_step = 0.2   
        
        # --- 代价权重 ---
        self.w_collision = 2000.0  
        self.w_dynamic_risk = 200.0 
        self.w_smoothness = 7.0    
        self.w_lat_diff = 1.5      
        self.w_efficiency = 1.5    
        self.w_ref_diff = 3.0 
        self.w_time = 0.5 
        
        # --- 风险场参数 ---
        self.sensor_radius = 6.0   
        
        # --- 优化参数 ---
        self.max_candidates = 50