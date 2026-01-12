import numpy as np
import heapq
import math
from utils import is_direct_line_of_sight, is_path_segment_safe

class EnhancedAStar:
    def __init__(self, config):
        self.config = config

    def _heuristic(self, curr, goal, obs_dist, map_diag):
        h = math.hypot(curr[0] - goal[0], curr[1] - goal[1])
        r, c = int(curr[0]), int(curr[1])
        if 0 <= r < obs_dist.shape[0] and 0 <= c < obs_dist.shape[1]:
            safety_penalty = max(0, self.config.safetyMargin - obs_dist[r, c])
            return h + (2 * min(1.0, h / map_diag)) * safety_penalty
        return h

    def plan(self, grid, start, goal, obs_dist):
        rows, cols = grid.shape
        g_score = np.full((rows, cols), np.inf); g_score[start] = 0
        visited = np.zeros((rows, cols), dtype=bool)
        open_list = [(0, start)]; came_from = {}
        map_diag = math.hypot(rows, cols)
        
        while open_list:
            _, current = heapq.heappop(open_list)
            if visited[current]: continue
            visited[current] = True
            if current == goal: return self._reconstruct(came_from, current)
            
            for dr, dc, cost in [(0,1,1),(0,-1,1),(1,0,1),(-1,0,1),(1,1,1.414),(1,-1,1.414),(-1,1,1.414),(-1,-1,1.414)]:
                nr, nc = current[0] + dr, current[1] + dc
                if not (0 <= nr < rows and 0 <= nc < cols) or grid[nr, nc] == 1 or obs_dist[nr, nc] < self.config.safetyMargin: continue
                if not is_path_segment_safe(current, (nr, nc), grid, obs_dist, self.config.safetyMargin): continue
                
                penalty = 0.0
                if current in came_from:
                    if not (self.config.dynamicTurnCost and is_direct_line_of_sight((nr, nc), goal, grid, obs_dist, self.config.safetyMargin)):
                        prev = came_from[current]
                        v1, v2 = (current[0]-prev[0], current[1]-prev[1]), (dr, dc)
                        cos_t = max(-1, min(1, (v1[0]*v2[0]+v1[1]*v2[1])/(math.hypot(*v1)*cost + 1e-9)))
                        angle = math.degrees(math.acos(cos_t))
                        if angle >= self.config.minTurnAngle:
                            ratio = angle / self.config.maxTurnAngle
                            penalty = self.config.turnCostWeight * (5*(ratio**3) if angle > self.config.maxTurnAngle else ratio**2)
                
                tg = g_score[current] + cost + penalty
                if tg < g_score[nr, nc]:
                    came_from[(nr, nc)] = current
                    g_score[nr, nc] = tg
                    heapq.heappush(open_list, (tg + self._heuristic((nr, nc), goal, obs_dist, map_diag), (nr, nc)))
        return np.array([])

    def _reconstruct(self, came_from, current):
        path = [current]
        while current in came_from: current = came_from[current]; path.append(current)
        return np.array(path[::-1])