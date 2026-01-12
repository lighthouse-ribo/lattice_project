import numpy as np
import math

def bresenham(r1, c1, r2, c2):
    r1, c1, r2, c2 = int(round(r1)), int(round(c1)), int(round(r2)), int(round(c2))
    points = []
    dx, dy = abs(c2 - c1), abs(r2 - r1)
    steep = dy > dx
    if steep: r1, c1 = c1, r1; r2, c2 = c2, r2
    if c1 > c2: c1, c2 = c2, c1; r1, r2 = r2, r1
    dx, dy = c2 - c1, abs(r2 - r1)
    error, r = dx // 2, r1
    r_step = 1 if r1 < r2 else -1
    for c in range(c1, c2 + 1):
        points.append((c, r) if steep else (r, c))
        error -= dy
        if error < 0: r += r_step; error += dx
    return points

def is_direct_line_of_sight(p1, p2, grid, obs_dist, safety_margin):
    points = bresenham(p1[0], p1[1], p2[0], p2[1])
    rows, cols = grid.shape
    for r, c in points:
        if not (0 <= r < rows and 0 <= c < cols): return False
        if grid[r, c] == 1 or obs_dist[r, c] < safety_margin: return False
    return True

def is_path_segment_safe(p1, p2, grid, obs_dist, margin):
    points = bresenham(p1[0], p1[1], p2[0], p2[1])
    rows, cols = grid.shape
    for r, c in points:
        if not (0 <= r < rows and 0 <= c < cols): return False
        if grid[r, c] == 1 or obs_dist[r, c] < margin: return False
    return True

def calc_reference_analysis(path_points):
    if len(path_points) < 2: return [], []
    rx = np.array([p[0] for p in path_points])
    ry = np.array([p[1] for p in path_points])
    dx, dy = np.gradient(rx), np.gradient(ry)
    ddx, ddy = np.gradient(dx), np.gradient(dy)
    curvature = (dx * ddy - dy * ddx) / (np.power(dx**2 + dy**2, 1.5) + 1e-9)
    s = np.concatenate(([0], np.cumsum(np.sqrt(np.diff(rx)**2 + np.diff(ry)**2))))
    return s, curvature

def b_spline_smooth(path, alpha):
    if len(path) < 4: return path
    n = len(path)
    num_steps = int(math.ceil(n / (alpha/2)))
    def basis(u):
        u2, u3 = u*u, u*u*u
        return (1-u)**3/6, (3*u3-6*u2+4)/6, (-3*u3+3*u2+3*u+1)/6, u3/6
    smooth_points = []
    for i in range(num_steps):
        val = (i / (num_steps - 1)) * (n - 3)
        idx = min(int(val), n - 4)
        u_local = val - idx
        b = basis(u_local)
        p = path[idx:idx+4]
        x = sum(b[j]*p[j][0] for j in range(4))
        y = sum(b[j]*p[j][1] for j in range(4))
        smooth_points.append((x, y))
    res = np.array(smooth_points)
    for _ in range(3):
        for k in range(1, len(res)-1): res[k] = 0.6*res[k] + 0.2*res[k-1] + 0.2*res[k+1]
    res[0], res[-1] = path[0], path[-1]
    return res

def optimize_with_safety(path, grid, obs_dist, margin):
    if len(path) < 2: return path
    optimized, (rows, cols) = [path[0]], grid.shape
    for i in range(1, len(path)-1):
        curr = path[i]
        r, c = int(round(curr[0])), int(round(curr[1]))
        if not (0 <= r < rows and 0 <= c < cols) or grid[r, c] == 1 or obs_dist[r, c] < margin:
            mid = (optimized[-1] + path[i+1]) * 0.5
            found = False
            for dist in [1.0, 2.0]:
                for dr, dc in [(1,0),(-1,0),(0,1),(0,-1),(0.7,0.7),(0.7,-0.7),(-0.7,0.7),(-0.7,-0.7)]:
                    cand = mid + np.array([dr, dc]) * dist
                    cr, cc = int(round(cand[0])), int(round(cand[1]))
                    if 0 <= cr < rows and 0 <= cc < cols and grid[cr, cc] == 0 and obs_dist[cr, cc] >= margin:
                        optimized.append(cand); found = True; break
                if found: break
            if not found: optimized.append(mid)
        else: optimized.append(curr)
    optimized.append(path[-1])
    return np.array(optimized)

def fix_sharp_turns(path, max_angle):
    if len(path) < 3: return path
    new_path = [path[0]]
    for i in range(1, len(path)-1):
        v1, v2 = path[i]-path[i-1], path[i+1]-path[i]
        n1, n2 = math.hypot(*v1), math.hypot(*v2)
        new_path.append(path[i])
        if n1 > 1e-6 and n2 > 1e-6:
            angle = math.degrees(math.acos(max(-1, min(1, np.dot(v1, v2)/(n1*n2)))))
            if angle > max_angle: new_path.append(((path[i-1]+path[i])*0.5 + (path[i]+path[i+1])*0.5)*0.5)
    new_path.append(path[-1])
    return np.array(new_path)