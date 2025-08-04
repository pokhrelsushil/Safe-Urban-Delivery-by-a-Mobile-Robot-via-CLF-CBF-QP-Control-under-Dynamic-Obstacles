import numpy as np
from math import sin, cos, atan2, sqrt
from scipy.optimize import minimize

class UnicycleModel:
    """
    Unicycle robot model with state [x, y, theta].
    """
    def __init__(self, x0, y0, theta0, dt):
        self.x = x0
        self.y = y0
        self.theta = theta0
        self.dt = dt  # simulation time step

    def state(self):
        """Return the current state as a numpy array [x, y, theta]."""
        return np.array([self.x, self.y, self.theta])
    
    def update(self, v, w):
        """Update the robot state by applying control (v, w) for one time step."""
        # Simple Euler integration of the kinematics (Eq. 1)
        self.x     += v * cos(self.theta) * self.dt
        self.y     += v * sin(self.theta) * self.dt
        self.theta += w * self.dt
        # Normalize theta to [-pi, pi] for numerical stability
        self.theta = atan2(sin(self.theta), cos(self.theta))
        # (atan2 ensures theta stays within a principal range)

class CLF_CBF_QP_Controller:
    """
    CLF-CBF-QP controller for the unicycle model.
    - Ensures stability towards the goal using a CLF.
    - Enforces safety with CBF constraints for dynamic obstacles.
    """
    def __init__(self, goal, safe_radius=0.5, v_max=1.0, w_max=1.0, 
                 clf_rate=1.0, cbf_rate=1.0, slack_weight=100.0):
        """
        Initialize the controller.
        :param goal: tuple (x_goal, y_goal)
        :param safe_radius: safety distance (m) to maintain from obstacles
        :param v_max: maximum linear speed (m/s)
        :param w_max: maximum angular speed (rad/s)
        :param clf_rate: CLF decay rate (c in Eq. 3)
        :param cbf_rate: CBF coefficient (gamma in Eq. 5)
        :param slack_weight: weight for CLF slack variable in the QP cost
        """
        self.goal = np.array(goal, dtype=float)
        self.safe_radius = safe_radius
        self.v_max = v_max
        self.w_max = w_max
        self.c = clf_rate       # rate for CLF
        self.gamma = cbf_rate   # rate for CBF
        self.slack_weight = slack_weight
        self.last_solution = np.array([0.0, 0.0, 0.0])  # [v, w, slack] from last solve (for warm start)

    def control(self, state, obstacle_list):
        """
        Compute control (v, w) given current state and list of dynamic obstacles.
        :param state: array [x, y, theta] for robot
        :param obstacle_list: list of tuples [(obs_x, obs_y, obs_vx, obs_vy), ...] for each obstacle
        :return: tuple (v, w) optimal control command
        """
        x, y, theta = state
        x_goal, y_goal = self.goal
        # Compute CLF terms
        # Distance to goal:
        diff_x = x - x_goal
        diff_y = y - y_goal
        V = diff_x**2 + diff_y**2  # CLF (Eq. 2)
        # Gradients for CLF:
        # dV/dx = 2*(x - x_goal), dV/dy = 2*(y - y_goal)
        # L_g V (effect of control on V dot) has only v component:
        coeff_Vdot_v = 2*(diff_x * cos(theta) + diff_y * sin(theta))
        # Constant term in CLF constraint (c * V):
        const_V = self.c * V

        # Formulate QP components
        # Decision variables: [v, w, slack]
        # Objective: minimize v^2 + w^2 + slack_weight * slack^2
        def objective(vars):
            v, w, slack = vars
            return v**2 + w**2 + self.slack_weight * (slack**2)
        def objective_grad(vars):
            # Gradient of the objective function
            v, w, slack = vars
            return np.array([2*v, 2*w, 2*self.slack_weight * slack])

        # Inequality constraints g(x) >= 0 (SLSQP form). We'll create a list of constraints.
        constraints = []

        # 1. CLF constraint: slack - (L_g V * u + c V) >= 0  (Eq. 3 rearranged)
        def clf_constraint(vars):
            v, w, slack = vars
            return slack - (coeff_Vdot_v * v + const_V)
        def clf_constraint_jac(vars):
            # Jacobian: derivative w.rt [v, w, slack]
            # ∂/∂v = -coeff_Vdot_v, ∂/∂w = 0, ∂/∂slack = 1
            return np.array([-coeff_Vdot_v, 0.0, 1.0])
        constraints.append({'type': 'ineq', 'fun': clf_constraint, 'jac': clf_constraint_jac})

        # 2. CBF constraints for each obstacle: L_f h + L_g h * u + gamma * h >= 0
        # For our model, L_f h = -2((x-x_i) v_{x,i} + (y-y_i) v_{y,i}) (obstacle motion effect),
        # and L_g h has only v component: 2((x - x_i)*cosθ + (y - y_i)*sinθ).
        for (obs_x, obs_y, obs_vx, obs_vy) in obstacle_list:
            diff_ox = x - obs_x
            diff_oy = y - obs_y
            # Compute h and its components
            h = diff_ox**2 + diff_oy**2 - (self.safe_radius**2)
            coeff_hdot_v = 2*(diff_ox * cos(theta) + diff_oy * sin(theta))
            const_hdot   = -2*(diff_ox * obs_vx + diff_oy * obs_vy) + self.gamma * h
            # CBF constraint g(x) = coeff_hdot_v * v + const_hdot >= 0
            # (Note: no dependence on w or slack)
            def cbf_constraint(vars, coeff=coeff_hdot_v, const=const_hdot):
                v = vars[0]
                # (we ignore vars[1], vars[2] since w and slack do not appear)
                return coeff * v + const
            def cbf_constraint_jac(vars, coeff=coeff_hdot_v):
                # Jacobian w.rt [v,w,slack] is [coeff, 0, 0]
                return np.array([coeff, 0.0, 0.0])
            constraints.append({'type': 'ineq', 'fun': cbf_constraint, 'jac': cbf_constraint_jac})

        # 3. Actuator bounds and slack bound as inequalities
        # v_max: v_max - v >= 0  -> g(x) = v_max - v
        constraints.append({'type': 'ineq', 'fun': lambda vars: self.v_max - vars[0],
                            'jac': lambda vars: np.array([-1.0, 0.0, 0.0])})
        # v_min (non-negativity): v >= 0 -> g(x) = v (since we require v>=0)
        constraints.append({'type': 'ineq', 'fun': lambda vars: vars[0],
                            'jac': lambda vars: np.array([1.0, 0.0, 0.0])})
        # w_max: w_max - w >= 0 -> g(x) = w_max - w
        constraints.append({'type': 'ineq', 'fun': lambda vars: self.w_max - vars[1],
                            'jac': lambda vars: np.array([0.0, -1.0, 0.0])})
        # w_min: w - (-w_max) >= 0 -> w + w_max >= 0
        constraints.append({'type': 'ineq', 'fun': lambda vars: vars[1] + self.w_max,
                            'jac': lambda vars: np.array([0.0, 1.0, 0.0])})
        # slack >= 0: g(x) = slack
        constraints.append({'type': 'ineq', 'fun': lambda vars: vars[2],
                            'jac': lambda vars: np.array([0.0, 0.0, 1.0])})

        # Initial guess for solver: use last solution for warm start
        x0 = np.array(self.last_solution)
        # Ensure initial guess respects bounds (just in case)
        x0[0] = np.clip(x0[0], 0, self.v_max)
        x0[1] = np.clip(x0[1], -self.w_max, self.w_max)
        if x0[2] < 0:
            x0[2] = 0.0

        # Solve the QP using SLSQP
        res = minimize(fun=objective, x0=x0, jac=objective_grad,
                       constraints=constraints, method='SLSQP',
                       options={'ftol': 1e-6, 'maxiter': 100, 'disp': False})
        if not res.success:
            # If solver fails (should not happen in normal conditions), fallback to safe stop
            v_opt, w_opt, slack_opt = 0.0, 0.0, 0.0
        else:
            v_opt, w_opt, slack_opt = res.x
        # Save solution for next iteration warm start
        self.last_solution = np.array([v_opt, w_opt, slack_opt])
        # Enforce bounds explicitly (to counter any minor numerical overshoot)
        if v_opt < 0:   v_opt = 0.0
        if v_opt > self.v_max: v_opt = self.v_max
        if w_opt > self.w_max:  w_opt = self.w_max
        if w_opt < -self.w_max: w_opt = -self.w_max
        return float(v_opt), float(w_opt)

# Example usage (simulation):
if __name__ == "__main__":
    # Simulation parameters
    dt = 0.05  # 20 Hz control
    robot = UnicycleModel(x0=0.0, y0=0.0, theta0=0.0, dt=dt)
    controller = CLF_CBF_QP_Controller(goal=(8.0, 0.0), safe_radius=0.5,
                                       v_max=1.0, w_max=1.0, clf_rate=1.0, cbf_rate=1.0, slack_weight=100.0)
    # Define a moving obstacle (pedestrian) path:
    # Starts at (4,-2) and moves upward (positive Y) at 0.5 m/s.
    obs_path = lambda t: (4.0, -2.0 + 0.5*t, 0.0, 0.5)  # returns (x, y, vx, vy)
    T_max = 10.0  # simulate 10 seconds
    t = 0.0

    # Logging for analysis
    log_states = []
    log_controls = []

    while t < T_max:
        state = robot.state()
        # Get obstacle state at current time
        obs = [obs_path(t)]  # single obstacle scenario; can add more to list
        # Compute control
        v_cmd, w_cmd = controller.control(state, obs)
        # Apply control
        robot.update(v_cmd, w_cmd)
        # Log data
        log_states.append((*state, ))  # robot state before update
        log_controls.append((v_cmd, w_cmd))
        # Increment time
        t += dt

    # Convert logs to numpy arrays for analysis (if needed)
    log_states = np.array(log_states)   # shape (N, 3) [x, y, theta] over time
    log_controls = np.array(log_controls)  # shape (N, 2) [v, w] over time

    # Print final position to verify it reaches near the goal
    final_pos = log_states[-1, 0:2]
    print("Final position:", final_pos, "Goal:", controller.goal)
    min_dist = np.inf
    for (x,y), (obs_x, obs_y, _, _) in zip(log_states[:,0:2], map(lambda tt: obs_path(tt), np.arange(0, T_max, dt))):
        dist = sqrt((x-obs_x)**2 + (y-obs_y)**2)
        if dist < min_dist:
            min_dist = dist
    print("Minimum distance to obstacle during run:", min_dist)
