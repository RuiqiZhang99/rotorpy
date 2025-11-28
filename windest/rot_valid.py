import matplotlib.pyplot as plt
import numpy as np
import scipy as sp
import seaborn as sns
from convertToPickle import get_data 
import copy

sns.set_style("darkgrid")

def quat_to_R(quat):
    w, x, y, z = quat[0], quat[1], quat[2], quat[3]
    r0, r1, r2, r3 = w**2, x**2, y**2, z**2
    R = np.matrix([
        [r0+r1-r2-r3,    2*(x*y-w*z),    2*(x*z+w*y)],
        [2*(x*y+w*z),    r0-r1+r2-r3,    2*(y*z-w*x)],
        [2*(x*z-w*y),    2*(y*z+w*x),    r0-r1-r2+r3]
    ])
    return R

# --- Configurable Parameters ---
pickle_file_path = './windest/data/rotation.bag'  
vehicle_id = '115' 

# --- Load Data ---
dat, fname = get_data(['script', pickle_file_path]) 
print('Loaded pickle:', fname)

# --- Extract topics ---
est = dat['/estimator' + vehicle_id]
mocap = dat['/mocap_output' + vehicle_id]
tel = dat['/telemetry' + vehicle_id]
radioCmd = dat['/radio_command' + vehicle_id]

# Color list for consistent plotting
# colors = ['r', 'g', 'b']
t_start = 0 * 100
t_end = 25 * 100
colors = colors = sns.xkcd_palette(['tomato', 'amber', 'windows blue'])
colors_4 = ['r', 'g', 'b', 'c']


quat_est = radioCmd['debugvals'][:,:4][t_start:t_end]
R_est = radioCmd['debugvals'][:,4:13][t_start:t_end].reshape(-1,3,3)

R_comp = np.zeros_like(R_est)
for t in range(R_est.shape[0]):
    quat_t = quat_est[t]
    R_comp[t] = quat_to_R(quat_t)

# Calculate the Geometric Error
geo_dist = np.zeros((R_est.shape[0]))
elem_err = np.zeros_like(R_est)

for t in range(R_est.shape[0]):
    geo_dist[t] = np.arccos(np.clip((np.trace(R_comp[t].T@R_est[t]) - 1) / 2, -1, 1))
    elem_err[t] = R_est[t] -  R_comp[t]

print("Geometric Distance: ", geo_dist.mean())
print("Element-wise Error: ", elem_err.mean())

(fig, axes) = plt.subplots(nrows=3, ncols=3, sharex=True, num="Element-wise Error")
for i in range(3):
    for j in range(3):

        axes[i,j].plot(elem_err[:,i,j])
        axes[i,j].set_title("Element-wise Error")
        axes[i,j].set_xlabel("Time")
        axes[i,j].set_ylabel("Error")
        axes[i,j].set_ylim(-0.0001, 0.0001)
plt.show()

