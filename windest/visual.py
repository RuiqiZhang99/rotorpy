import matplotlib.pyplot as plt
import numpy as np
import scipy as sp
import seaborn as sns
from convertToPickle import get_data 
import copy

sns.set_style("darkgrid")

# --- Configurable Parameters ---
pickle_file_path = './data/flight_5.bag'  
vehicle_id = '119' 

# --- Load Data ---
dat, fname = get_data(['script', pickle_file_path]) 
print('Loaded pickle:', fname)

# --- Extract topics ---
est = dat['/estimator' + vehicle_id]
tel = dat['/telemetry' + vehicle_id]
radioCmd = dat['/radio_command' + vehicle_id]

# Color list for consistent plotting
# colors = ['r', 'g', 'b']
t_start = 10 * 100
t_end = 65 * 100
colors = colors = sns.xkcd_palette(['tomato', 'amber', 'windows blue'])
colors_4 = ['r', 'g', 'b', 'c']


pos_est = np.stack([est['posx'], est['posy'], est['posz']], axis=1)[t_start:t_end]
vel_est = np.stack([est['velx'], est['vely'], est['velz']], axis=1)[t_start:t_end]


att_est = np.stack([est['attroll'], est['attpitch']+0.02, est['attyaw']], axis=1)[t_start:t_end]
angvel_est = np.stack([est['angvelx'], est['angvely']+0.1, est['angvelz']], axis=1)[t_start:t_end]
acc_tel = np.stack([-tel['accelerometer'][:, 0], -tel['accelerometer'][:, 1], tel['accelerometer'][:, 2]], axis=1)[t_start:t_end]
hover_start = 0*100
hover_end = 2*100
acc_offset = np.mean(acc_tel[hover_start:hover_end, :], axis=0)
print(acc_offset)
r = np.sqrt(acc_offset[0]**2 + acc_offset[1]**2 + acc_offset[2]**2)
g = 9.81
acc_scale = g/r
a, b, c = acc_offset[0] * acc_scale, acc_offset[1] * acc_scale, acc_offset[2] * acc_scale
R_offset = np.array([
    [1-a**2/g*(g+c), -a*b/g*(g+c), -a/g],
    [-a*b/g*(g+c), 1-b**2/g*(g+c), -b/g],
    [a/g, b/g, c/g]
])
print(R_offset)
acc_tel *= acc_scale
acc_tel = (R_offset@acc_tel.T).T
acc_tel[:, 0] += 0.07
acc_tel[:, 1] -= 0.02

# Command
des_norm_thrust = np.stack([radioCmd['debugvals'][:,0]], axis=1)[t_start:t_end]
des_body_rates = np.stack([radioCmd['debugvals'][:,1], radioCmd['debugvals'][:,2], radioCmd['debugvals'][:,3]], axis=1)[t_start:t_end]

# Required by SysID   
quat_est = np.stack([est['attq1'], est['attq2'], est['attq3'], est['attq0']], axis=1)[t_start:t_end]
R_est = sp.spatial.transform.Rotation.from_quat(quat_est).as_matrix()
RT_est = np.transpose(R_est, axes=[0,2,1])  
vel_body = (RT_est@vel_est[..., np.newaxis])[:,:,0]


# --- Position ---

# --- Position Comparison ---
fig = plt.figure(figsize=(15, 7))
fig.suptitle("X-Y-Z Pos / Vel / Acc Data")
subplot_rows = 3
subplot_cols = 3

for i in range(subplot_rows):
    for j in range(subplot_cols):
        fig.add_subplot(subplot_rows, subplot_cols, i*subplot_cols + j + 1)

for j in range(subplot_rows):
    fig.axes[j*subplot_cols].plot(est['t'][t_start:t_end]-est['t'][t_start], pos_est[:, j], linestyle='-', color=colors[j], label='est_pos' + 'xyz'[j])
    fig.axes[j*subplot_cols].legend()
    fig.axes[j*subplot_cols+1].plot(est['t'][t_start:t_end]-est['t'][t_start], vel_est[:, j], linestyle='-', color=colors[j], label='est_vel' + 'xyz'[j])
    fig.axes[j*subplot_cols+1].legend()
    fig.axes[j*subplot_cols+2].plot(tel['t'][t_start:t_end]-tel['t'][t_start], acc_tel[:, j], linestyle='-', color=colors[j], label='acc' + 'xyz'[j])
    fig.axes[j*subplot_cols+2].legend()
fig.axes[0].legend()
fig.axes[1].legend()
fig.axes[2].legend()


fig = plt.figure(figsize=(15, 7))
fig.suptitle("X-Y-Z Orientation / Body Rates")
subplot_rows = 3
subplot_cols = 2

for i in range(subplot_rows):
    for j in range(subplot_cols):
        fig.add_subplot(subplot_rows, subplot_cols, i*subplot_cols + j + 1)

for j in range(subplot_rows):
    fig.axes[j*subplot_cols].plot(est['t'][t_start:t_end]-est['t'][t_start], att_est[:, j], linestyle='-', color=colors[j], label='est_att_' + 'xyz'[j])
    fig.axes[j*subplot_cols].legend()
    fig.axes[j*subplot_cols+1].plot(est['t'][t_start:t_end]-est['t'][t_start], angvel_est[:, j], linestyle='-', color=colors[j], label='est_angvel_' + 'xyz'[j])
    fig.axes[j*subplot_cols+1].legend()
fig.axes[0].legend()
fig.axes[1].legend()
fig.axes[2].legend()