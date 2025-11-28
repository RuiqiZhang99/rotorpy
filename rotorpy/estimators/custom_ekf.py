import numpy as np
from scipy.spatial.transform import Rotation
import copy


class WindEKF:
    """
    Wind EKF: 
        Given approximate dynamics near level flight, the wind EKF will produce an estimate of the local wind vector acting on the body. 
        It requires knowledge of the effective drag coefficient on each axis, which would be determined either from real flight or computed in simulation, and the mass of the vehicle. 
        The inputs to the filter are the mass normalized collective thrust and the body rates on each axis. 
        Measurements of body velocity, Euler angles, and acceleration are provided to the vehicle. 
        The filter estimates the Euler angles, body velocities, and wind velocities. 

        State space: 
            xhat = [phi, theta, psi, u, v, w, windx, windy, windz]
        Input space: 
            u = [T/m, p, q, r]
    """

    def __init__(self, quad_params, 
                        Q=np.diag(np.concatenate([0.01*np.ones(3), 0.01*np.ones(3), 0.01*np.ones(3)])),
                        R=np.diag(np.concatenate([0.0005*np.ones(3), 0.0005*np.ones(3), 0.0005*np.ones(3)])),
                        xhat0=np.array([0,0,0, 0,0,0, 0,0,0]), 
                        P0=1*np.eye(9),
                        dt=1/100,
                        ):
        """
        Inputs:
            quad_params, dict with keys specified in quadrotor_params.py
            Q, the process noise covariance
            R, the measurement noise covariance
            x0, the initial filter state
            P0, the initial state covariance
            dt, the time between predictions
        """
        # Quadrotor physical parameters.
        # Inertial parameters
        self.mass            = quad_params['mass'] # kg
        # Frame parameters
        self.c_Dx            = quad_params['c_Dx']  # drag coeff, N/(m/s)
        self.c_Dy            = quad_params['c_Dy']  # drag coeff, N/(m/s)
        self.c_Dz            = quad_params['c_Dz']  # drag coeff, N/(m/s)
        self.g = 9.81 # m/s^2
        # Filter parameters
        self.Q = Q
        self.R = R
        self.xhat = xhat0.astype(float).reshape(9,)
        self.P = P0.astype(float)
        self.innovation = np.zeros((9,))

        self.dt = float(dt)

        # Helpers
        self._e3b = np.array([0.0, 0.0, 1.0], dtype=float)
        self._pos_prev = None
        self._vel_world = np.zeros(3, dtype=float)
        self._vel_lpf_alpha = float(quad_params.get("vel_lpf_alpha", 0.7))  # LPF coef in [0,1)

        # Initialize the Jacobians at starting position and assuming hover thrust.  
        self.computeJacobians(self.xhat, np.array([self.g, 0, 0, 0], dtype=float))

    # ========================= Public API =========================
    def step(self, ctrl_cmd, pos_meas, att_meas, acc_meas):
        """
        This will perform both a propagate and update step in one for the sake of readability in other parts of the code.
        """
        self.propagate(ctrl_cmd)
        self.update(ctrl_cmd, pos_meas, att_meas, acc_meas)
        return self.pack_results()

    # ======================= Math helpers =========================
    def _skew(self, w):
        p, q, r = w
        return np.array([[ 0., -r,  q],
                         [ r,  0., -p],
                         [-q,  p,  0.]], dtype=float)

    def _euler_to_Rwb(self, rpy):
        """ZYX (yaw-pitch-roll) world-from-body rotation."""
        phi, theta, psi = float(rpy[0]), float(rpy[1]), float(rpy[2])
        sr, cr = np.sin(phi),  np.cos(phi)
        sp, cp = np.sin(theta), np.cos(theta)
        sy, cy = np.sin(psi),  np.cos(psi)
        Rz = np.array([[ cy, -sy, 0],[ sy,  cy, 0],[0,0,1]], dtype=float)
        Ry = np.array([[ cp, 0, sp],[ 0, 1, 0],[-sp, 0, cp]], dtype=float)
        Rx = np.array([[1,0,0],[0,cr,-sr],[0,sr,cr]], dtype=float)
        return Rz @ Ry @ Rx

    def _omega_to_eulerdot(self, rpy, omega_b):
        """ZYX convention: [phi_dot, theta_dot, psi_dot]^T = E(rpy) * [p,q,r]^T"""
        phi, theta = float(rpy[0]), float(rpy[1])
        p, q, r = omega_b
        sphi, cphi = np.sin(phi), np.cos(phi)
        tth = np.tan(theta)
        cth = np.cos(theta)
        cth = np.clip(cth, 1e-6, None)
        sec = 1.0 / cth

        phi_dot   = p + q*sphi*tth + r*cphi*tth
        theta_dot =     q*cphi      - r*sphi
        psi_dot   =     q*sphi*sec  + r*cphi*sec
        return np.array([phi_dot, theta_dot, psi_dot], dtype=float)

    # =================== EKF core functions =======================
    def propagate(self, ctrl_cmd):
        """
        Propagate occurs whenever an action u is taken.
        Inputs:
            ctrl_cmd, the controller command taken, this has to be converted to the appropriate control vector u depending on the filter model. 

        Outputs:
            xhat, the current state estimate after propagation
            P, the current covariance matrix after propagation
        """

        # Extract the appropriate u vector based on the controller commands.
        uk = copy.deepcopy(ctrl_cmd)

        # First propagate the dynamics using the process model
        self.xhat = self.process_model(self.xhat, uk)

        # Update the covariance matrix using the linearized version of the dynamics
        self.computeJacobians(self.xhat, uk)
        self.P = self.A @ self.P @ (self.A.T) + self.Q

        return self.pack_results()

    def update(self, ctrl_cmd, pos_meas, att_meas, acc_meas):
        """
        Update the estimate based on new sensor measurments. 
        Inputs:
            ctrl_cmd, the controller command taken, this has to be converted to the appropriate control vector u depending on the filter model. 
            pos_meas, the position measurements
            att_meas, the attitude measurements
            acc_meas, the acceleration measurements
        
        Outputs:
            xhat, the current state estimate after measurement update
            P, the current covariance matrix after measurement update
        """

        # Extract the appropriate u vector based on the controller commands.
        uk = copy.deepcopy(ctrl_cmd)

        # ---- Construct the measurement vector yk (9-dim):
        # 1) Euler angles (from mocap)
        euler_meas = np.asarray(att_meas, dtype=float).reshape(3,)

        # 2) Body-frame velocity from mocap position diff + rotation
        pos = np.asarray(pos_meas, dtype=float).reshape(3,)
        if self._pos_prev is None:
            vel_world_raw = np.zeros(3)
        else:
            vel_world_raw = (pos - self._pos_prev) / self.dt
        self._pos_prev = pos.copy()
        # LPF to reduce diff noise
        self._vel_world = vel_world_raw # self._vel_lpf_alpha*self._vel_world + (1.0-self._vel_lpf_alpha)*vel_world_raw
        R_wb = self._euler_to_Rwb(euler_meas)
        v_body_meas = R_wb.T @ self._vel_world

        # 3) Specific force (accelerometer)
        acc_meas = np.asarray(acc_meas, dtype=float).reshape(3,)

        yk = np.hstack([euler_meas, v_body_meas, acc_meas])

        # First linearize the measurement model. 
        self.computeJacobians(self.xhat, uk)

        # Now compute the Kalman gain
        S = self.C @ self.P @ (self.C.T) + self.R
        K = self.P @ (self.C.T) @ np.linalg.inv(S)

        # Next compute the posteriori distribution
        self.innovation = yk - self.measurement_model(self.xhat, uk)
        self.xhat = self.xhat + K @ self.innovation
        self.P = (np.eye(self.xhat.shape[0]) - K @ self.C) @ self.P

        return self.pack_results()

    def process_model(self, xk, uk):
        """
        Process model
        Inputs:
            xk, the current state estimate
            uk, the current control command
        Outputs:
            xkp1, the next state estimate
        """
        # State unpack
        phi, theta, psi = xk[0:3]
        vb = xk[3:6]                 # [u, v, w]
        wb = xk[6:9]                 # [windx, windy, windz]

        T_over_m, p, q, r = float(uk[0]), float(uk[1]), float(uk[2]), float(uk[3])
        omega = np.array([p, q, r], dtype=float)

        # Euler kinematics
        euler_dot = self._omega_to_eulerdot([phi, theta, psi], omega)

        # ---- Linear drag model ----
        # v_dot = T/m * e3 - (1/m) * diag(cD) * (v - w) - Omega * v
        D_over_m = np.diag([self.c_Dx, self.c_Dy, self.c_Dz]) / self.mass
        v_dot = T_over_m * self._e3b - (D_over_m @ (vb - wb)) - (self._skew(omega) @ vb)

        # Wind random walk
        w_dot = np.zeros(3)

        xdot = np.hstack([euler_dot, v_dot, w_dot])
        xkp1 = xk + xdot * self.dt
        return xkp1

    def measurement_model(self, xk, uk):
        """
        Measurement model
        """
        h = np.zeros_like(xk)

        # States
        phi, theta, psi = xk[0:3]
        vb = xk[3:6]
        wb = xk[6:9]

        # 1) Euler angles
        h[0:3] = np.array([phi, theta, psi])

        # 2) Body velocity
        h[3:6] = vb

        # 3) Specific force (accelerometer) with linear drag
        T_over_m = float(uk[0])
        D_over_m = np.diag([self.c_Dx, self.c_Dy, self.c_Dz]) / self.mass
        h[6:] = T_over_m * self._e3b - (D_over_m @ (vb - wb))

        return h

    def computeJacobians(self, x, u):
        """
        Compute the Jacobians of the process and measurement model at the operating points x and u.
        """
        # Unpack
        phi, theta, psi = x[0:3]
        vb = x[3:6]
        p, q, r = float(u[1]), float(u[2]), float(u[3])

        # ===== Process Jacobian A = ∂f/∂x =====
        A = np.zeros((9,9))

        # a) Euler part: euler_dot = E(rpy)*omega
        sphi, cphi = np.sin(phi), np.cos(phi)
        cth = np.cos(theta)
        cth = np.clip(cth, 1e-6, None)  # avoid singularity
        tth = np.tan(theta)
        sec = 1.0 / cth

        # f1 = p + q*sphi*tth + r*cphi*tth
        A[0,0] =  q*cphi*tth - r*sphi*tth      # ∂f1/∂phi
        A[0,1] = (q*sphi + r*cphi) * (sec**2)  # ∂f1/∂theta
        # f2 = q*cphi - r*sphi
        A[1,0] = -q*sphi - r*cphi              # ∂f2/∂phi
        # f3 = q*sphi*sec + r*cphi*sec
        A[2,0] =  q*cphi*sec - r*sphi*sec      # ∂f3/∂phi
        A[2,1] = (q*sphi + r*cphi) * (sec*tth) # ∂f3/∂theta

        # b) Velocity part: v_dot = T/m*e3 - (D/m)(v-w) - Ω v
        D_over_m = np.diag([self.c_Dx, self.c_Dy, self.c_Dz]) / self.mass
        Omega = self._skew(np.array([p,q,r], dtype=float))
        # ∂vdot/∂v = -D_over_m - Ω
        A[3:6, 3:6] = -D_over_m - Omega
        # ∂vdot/∂w = +D_over_m
        A[3:6, 6:9] = D_over_m

        # c) Wind part: w_dot = 0

        # ===== Measurement Jacobian C = ∂h/∂x =====
        C = np.zeros((9,9))
        # y[0:3] = euler
        C[0:3, 0:3] = np.eye(3)
        # y[3:6] = v_b
        C[3:6, 3:6] = np.eye(3)
        # y[6:9] = a_meas = T/m*e3 - (D/m)(v-w)
        # ∂h_acc/∂v = -D_over_m , ∂h_acc/∂w = +D_over_m
        C[6:9, 3:6] = -D_over_m
        C[6:9, 6:9] =  D_over_m

        # Discretize A with forward Euler
        self.A = np.eye(9) + A * self.dt
        self.C = C
        return

    def pack_results(self):
        return {'filter_state': self.xhat, 'covariance': self.P}





'''
class WindEKF:
    """
    Wind EKF: 
        Given approximate dynamics near level flight, the wind EKF will produce an estimate of the local wind vector acting on the body. 
        It requires knowledge of the effective drag coefficient on each axis, which would be determined either from real flight or computed in simulation, and the mass of the vehicle. 
        The inputs to the filter are the mass normalized collective thrust and the body rates on each axis. 
        Measurements of body velocity, Euler angles, and acceleration are provided to the vehicle. 
        The filter estimates the Euler angles, body velocities, and wind velocities. 

        State space: 
            xhat = [phi, theta, psi, u, v, w, windx, windy, windz]
        Input space: 
            u = [T/m, p, q, r]
    """

    def __init__(self, quad_params, 
                        Q=np.diag(np.concatenate([0.01*np.ones(3), 0.01*np.ones(3), 0.01*np.ones(3)])),
                        R=np.diag(np.concatenate([0.0005*np.ones(3), 0.0005*np.ones(3), 0.0005*np.ones(3)])),
                        # Q=np.diag(np.concatenate([0.5*np.ones(3),0.7*np.ones(3),0.1*np.ones(3)])),
                        # R=np.diag(np.concatenate([0.0005*np.ones(3),0.0010*np.ones(3),np.sqrt(100/2)*(0.38**2)*np.ones(3)])), 
                        xhat0=np.array([0,0,0, 0,0,0, 0,0,0]), 
                        P0=1*np.eye(9),
                        dt=1/100,
                        ):
        """
        Inputs:
            quad_params, dict with keys specified in quadrotor_params.py
            Q, the process noise covariance
            R, the measurement noise covariance
            x0, the initial filter state
            P0, the initial state covariance
            dt, the time between predictions
        """
        # Quadrotor physical parameters.
        # Inertial parameters
        self.mass            = quad_params['mass'] # kg

        # Frame parameters
        self.c_Dx            = quad_params['c_Dx']  # drag coeff, N/(m/s)**2
        self.c_Dy            = quad_params['c_Dy']  # drag coeff, N/(m/s)**2
        self.c_Dz            = quad_params['c_Dz']  # drag coeff, N/(m/s)**2

        self.g = 9.81 # m/s^2

        # Filter parameters
        self.Q = Q
        self.R = R
        self.xhat = xhat0
        self.P = P0

        self.innovation = np.zeros((9,))

        self.dt = dt

        # Initialize the Jacobians at starting position and assuming hover thrust.  
        self.computeJacobians(self.xhat, np.array([self.g, 0, 0, 0]))

    def step(self, controller_command, accelerometer, euler_angles, body_speed):
        """
        This will perform both a propagate and update step in one for the sake of readability in other parts of the code.
        """
        self.propagate(controller_command)
        self.update(controller_command, accelerometer, euler_angles, body_speed)

        return self.pack_results()

    def propagate(self, controller_command):
        """
        Propagate occurs whenever an action u is taken.
        Inputs:
            controller_command, the controller command taken, this has to be converted to the appropriate control vector u depending on the filter model. 

        Outputs:
            xhat, the current state estimate after propagation
            P, the current covariance matrix after propagation
        """

        # Extract the appropriate u vector based on the controller commands.
        uk = copy.deepcopy(controller_command)

        # First propagate the dynamics using the process model
        self.xhat = self.process_model(self.xhat, uk)

        # Update the covariance matrix using the linearized version of the dynamics
        self.computeJacobians(self.xhat, uk)
        self.P = self.A@self.P@(self.A.T) + self.Q

        return self.pack_results

    def update(self, controller_command, accelerometer, euler_angles, body_speed):
        """
        Update the estimate based on new sensor measurments. 
        Inputs:
            controller_command, the controller command taken, this has to be converted to the appropriate control vector u depending on the filter model. 
            imu_measurement, contains measurements from an inertial measurement unit. These measurements are noisy, potentially biased, and potentially off-axis. The measurement
                        is specific acceleration, i.e., total force minus gravity. 
            mocap_measurement, provides noisy measurements of pose and twist. 
        
        Outputs:
            xhat, the current state estimate after measurement update
            P, the current covariance matrix after measurement update
        """

        # Extract the appropriate u vector based on the controller commands.
        
        uk = copy.deepcopy(controller_command)
        # Construct the measurement vector yk
        # euler_angles = quaternion.as_euler('zyx', degrees=False)  # Get Euler angles from current orientation
        # inertial_speed = mocap_measurement['v']
        # body_speed = (orientation.as_matrix()).T@inertial_speed
        yk = np.array([euler_angles[0],                 # phi
                       euler_angles[1],                 # theta
                       euler_angles[2],                 # psi
                       body_speed[0],                   # vx
                       body_speed[1],                   # vy
                       body_speed[2],                   # vz
                       accelerometer[0],     # body x acceleration
                       accelerometer[1],     # body y acceleration
                       accelerometer[2]      # body z acceleration
                       ])
        
        # First linearize the measurement model. 
        self.computeJacobians(self.xhat, uk)

        # Now compute the Kalman gain
        K = self.P@(self.C.T)@np.linalg.inv(self.C@self.P@(self.C.T) + self.R)

        # Next compute the posteriori distribution
        self.innovation = yk - self.measurement_model(self.xhat, uk)
        self.xhat = self.xhat + K@self.innovation
        self.P = (np.eye(self.xhat.shape[0]) - K@self.C)@self.P

        return self.pack_results()

    def process_model(self, xk, uk):
        """
        Process model
        """

        va = np.sqrt((xk[3]-xk[6])**2 + (xk[4]-xk[7])**2 + (xk[5]-xk[8])**2)  # Compute the norm of the airspeed vector

        # The process model is integrated using forward Euler. 
        xdot = np.array([uk[1] + xk[0]*xk[1]*uk[2] + xk[2]*uk[3], 
                        uk[2] - xk[0]*uk[3], 
                        xk[0]*uk[2] + uk[3], 
                        -self.c_Dx/self.mass*(xk[3]-xk[6])*va + self.g*xk[1] + xk[4]*uk[3] - xk[5]*uk[1],
                        -self.c_Dy/self.mass*(xk[4]-xk[7])*va - self.g*xk[0] + xk[5]*uk[1] - xk[3]*uk[3], 
                        uk[0] - self.c_Dz/self.mass*(xk[5]-xk[8])*va - self.g + xk[3]*uk[2] - xk[4]*uk[1], 
                        0,
                        0,
                        0])

        xkp1 = xk + xdot*self.dt

        return xkp1
    
    def measurement_model(self, xk, uk):
        """
        Measurement model
        """

        h = np.zeros(xk.shape)

        va = np.sqrt((xk[3]-xk[6])**2 + (xk[4]-xk[7])**2 + (xk[5]-xk[8])**2)  # Compute the norm of the airspeed vector

        h[0:3] = np.hstack((np.eye(3), np.zeros((3,6))))@(xk)
        h[3:6] = np.hstack((np.zeros((3,3)), np.eye(3), np.zeros((3,3))))@(xk)

        h[6:] = np.array([-self.c_Dx/self.mass*(xk[3]-xk[6])*va, 
                          -self.c_Dy/self.mass*(xk[4]-xk[7])*va,
                          uk[0]-self.c_Dz/self.mass*(xk[5]-xk[8])*va])

        return h

    def computeJacobians(self, x, u):
        """
        Compute the Jacobians of the process and measurement model at the operating points x and u.
        """

        va = np.sqrt((x[3]-x[6])**2 + (x[4]-x[7])**2 + (x[5]-x[8])**2)  # Compute the norm of the airspeed vector

        # Partial derivatives of va for chain rule
        dvadu = (x[3]-x[6])/va
        dvadv = (x[4]-x[7])/va
        dvadw = (x[5]-x[8])/va
        dvadwx = -dvadu
        dvadwy = -dvadv
        dvadwz = -dvadw

        kx = self.c_Dx/self.mass
        ky = self.c_Dy/self.mass
        kz = self.c_Dz/self.mass

        vax = x[3] - x[6]
        vay = x[4] - x[7]
        vaz = x[5] - x[8]

        self.A = np.array([[x[1]*u[2], x[0]*u[2] + u[3], 0, 0, 0, 0, 0, 0, 0],
                           [-u[3], 0, 0, 0, 0, 0, 0, 0, 0],
                           [ u[2], 0, 0, 0, 0, 0, 0, 0, 0],
                           [0, self.g, 0, -kx*(dvadu*vax + va), u[3] - kx*(dvadv*vax), -u[1] - kx*(dvadw*vax), -kx*(dvadwx*vax-va), -kx*(dvadwy*vax), -kx*(dvadwz*vax)],
                           [-self.g, 0, 0, -ky*(dvadu*vay)-u[3], -ky*(dvadv*vay + va), u[1]-ky*(dvadw*vay), -ky*(dvadwx*vay), -ky*(dvadv*vay - va), -ky*(dvadw*vay)],
                           [0, 0, 0, u[2] - kz*(dvadu*vaz), -u[1] - kz*(dvadv*vaz), -kz*(dvadw*vaz + va), -kz*(dvadwx*vaz), -kz*(dvadwy*vaz), -kz*(dvadwz*vaz - va)],
                           [0, 0, 0, 0, 0, 0, 0, 0, 0],
                           [0, 0, 0, 0, 0, 0, 0, 0, 0],
                           [0, 0, 0, 0, 0, 0, 0, 0, 0]])

        self.C = np.array([[1, 0, 0, 0, 0, 0, 0, 0, 0],
                           [0, 1, 0, 0, 0, 0, 0, 0, 0],
                           [0, 0, 1, 0, 0, 0, 0, 0, 0],
                           [0, 0, 0, 1, 0, 0, 0, 0, 0],
                           [0, 0, 0, 0, 1, 0, 0, 0, 0],
                           [0, 0, 0, 0, 0, 1, 0, 0, 0],
                           [0, 0, 0, -kx*(dvadu*vax + va),  -kx*(dvadv*vax), -kx*(dvadw*vax), -kx*(dvadwx*vax-va), -kx*(dvadwy*vax), -kx*(dvadwz*vax)],
                           [0, 0, 0, -ky*(dvadu*vay), -ky*(dvadv*vay + va), -ky*(dvadw*vay), -ky*(dvadwx*vay), -ky*(dvadv*vay - va), -ky*(dvadw*vay)],
                           [0, 0, 0, -kz*(dvadu*vaz), -kz*(dvadv*vaz), -kz*(dvadw*vaz + va), -kz*(dvadwx*vaz), -kz*(dvadwy*vaz), -kz*(dvadwz*vaz - va)]])

        return

    def pack_results(self):
        # return {'euler_est': self.xhat[0:3], 'v_est': self.xhat[3:6], 'wind_est': self.xhat[6:9],
        #          'covariance': self.P, 'innovation': self.innovation}
        return {'filter_state': self.xhat, 'covariance': self.P}
'''