#!/usr/bin/env python3
import numpy as np
import os
import sys
from matplotlib import pyplot as plt
from FEM_Initialize import FEA_2d_heat
import matplotlib
import csv

# Note must run with 2DHeat Enviroment
sys.path.append('/Users/nwade/PycharmProjects/StochasticPINN')

def inputUncertaintyLHS(coords, mesh, n_dim, Npt, xi_min, xi_max):
    x = np.linspace(coords[0][0], coords[0][1], mesh[0])
    y = np.linspace(coords[1][0], coords[1][1], mesh[1])

    tmp = np.meshgrid(x, y)
    xv = np.ndarray.flatten(tmp[0])
    yv = np.ndarray.flatten(tmp[1])

    # Set Auto-correlation Function
    k0 = .03
    r = np.exp(-k0 * (xv + yv) ** 2)*np.cos(xv) + np.exp(-k0 * 2 * (xv + yv) ** 3)*np.cos(yv)
    r = r / max(r) #used to normalize the field if desired.

    # Plot Auto-correlation Function
    #ac = np.reshape(r, [51,51])
    #X, Y = np.meshgrid(x, y)
    #fig = plt.figure(figsize=(10, 8), tight_layout=True)
    #ax = fig.add_subplot(111, projection='3d')
    #ax.plot_surface(X, Y, ac, cmap='viridis')
    #plt.title('Auto Correlation Field')
    #ax.view_init(elev=30, azim=60)
    #plt.show()

    fcov = np.zeros([mesh[0] * mesh[1], mesh[0] * mesh[1]])
    flim = np.array([xi_min, xi_max])  # Sets bound for scaling Chebychev roots
    jvx0 = np.arange(0, mesh[0])
    jvy0 = np.arange(0, mesh[1])
    for j in range(0, mesh[0] * mesh[1]):
        jy = j // mesh[0]
        jx = j - mesh[0] * jy
        jvx = np.abs(jvx0 - jx)
        jvy = np.abs(jvy0 - jy)
        jvxt = np.tile(jvx, mesh[1])
        jvyt = np.repeat(jvy, mesh[0])
        jv = mesh[0] * jvyt + jvxt
        fcov[j, :] = r[jv]
    (wlam, vhat0) = np.linalg.eigh(fcov)
    i1 = np.argsort(-wlam)
    wlam = wlam[i1]
    vhat0 = vhat0[:, i1]
    pts = np.random.rand(Npt, n_dim)
    yhat = (flim[1] - flim[0]) * pts + flim[0]
    mux = 0.0
    sigx = 1.0
    yhat = ((yhat - mux) / sigx).astype(np.float32)
    vhat = vhat0[:, 0:n_dim]

    return yhat, wlam, vhat

def GetFenicsSolution(coordinate_domain, nelem, Npt, numgp, Element_size, yhat, vhat, wlam, ndim, alpha, Dist, cps):
    x_l = float(coordinate_domain[0][0])
    x_u = float(coordinate_domain[0][1])
    y_l = float(coordinate_domain[1][0])
    y_u = float(coordinate_domain[1][1])
    Num_elem_x = int(nelem[0])
    Num_elem_y = int(nelem[1])
    gauss_legendre = np.polynomial.legendre.leggauss(numgp)
    p_loc_x = np.linspace(coordinate_domain[0][0], coordinate_domain[0][1], nelem[0])[1:-2] + Element_size / 2
    p_loc_y = np.linspace(coordinate_domain[1][0], coordinate_domain[1][1], nelem[1])[1:-2] + Element_size / 2
    delta_x = Element_size / 2 / gauss_legendre[0][1]
    delta_y = Element_size / 2 / gauss_legendre[0][1]

    Solution_log_0 = np.zeros([Npt, (Num_elem_x) * (Num_elem_y) + cps[0]**2*numgp**2])
    Solution_log_1 = np.zeros([Npt, (Num_elem_x) * (Num_elem_y) + cps[1]**2*numgp**2])
    Solution_log_2 = np.zeros([Npt, (Num_elem_x) * (Num_elem_y) + cps[2]**2*numgp**2])
    Solution_log_3 = np.zeros([Npt, (Num_elem_x) * (Num_elem_y) + cps[3]**2*numgp**2])
    Solution_log_4 = np.zeros([Npt, (Num_elem_x) * (Num_elem_y) + cps[4]**2*numgp**2])
    Solution_log_5 = np.zeros([Npt, (Num_elem_x) * (Num_elem_y) + cps[5] ** 2 * numgp ** 2])
    Solution_log_6 = np.zeros([Npt, (Num_elem_x) * (Num_elem_y) + cps[6] ** 2 * numgp ** 2])
    Solution_log_7 = np.zeros([Npt, (Num_elem_x) * (Num_elem_y) + cps[7] ** 2 * numgp ** 2])
    Solution_log_8 = np.zeros([Npt, (Num_elem_x) * (Num_elem_y) + cps[8] ** 2 * numgp ** 2])
    Solution_log_9 = np.zeros([Npt, (Num_elem_x) * (Num_elem_y) + cps[9] ** 2 * numgp ** 2])
    Solution_log_10 = np.zeros([Npt, (Num_elem_x) * (Num_elem_y) + cps[10] ** 2 * numgp ** 2])
    Solution_log_11 = np.zeros([Npt, (Num_elem_x) * (Num_elem_y) + cps[11] ** 2 * numgp ** 2])
    Solution_log_12 = np.zeros([Npt, (Num_elem_x) * (Num_elem_y) + cps[12] ** 2 * numgp ** 2])
    Solution_log_13 = np.zeros([Npt, (Num_elem_x) * (Num_elem_y) + cps[13] ** 2 * numgp ** 2])

    # Create a 50x50 grid of x and y values
    x = np.linspace(0, 1, nelem[0])
    y = np.linspace(0, 1, nelem[1])
    X, Y = np.meshgrid(x, y)

    for n in range(Npt):
        Solution = FEA_2d_heat(x_l, x_u, y_l, y_u, Element_size, yhat[n], vhat, wlam, alpha)
        Solution_log_0[n, 0:(Num_elem_x) * (Num_elem_y)] = Solution
        Solution_log_1[n, 0:(Num_elem_x) * (Num_elem_y)] = Solution
        Solution_log_2[n, 0:(Num_elem_x) * (Num_elem_y)] = Solution
        Solution_log_3[n, 0:(Num_elem_x) * (Num_elem_y)] = Solution
        Solution_log_4[n, 0:(Num_elem_x) * (Num_elem_y)] = Solution
        Solution_log_5[n, 0:(Num_elem_x) * (Num_elem_y)] = Solution
        Solution_log_6[n, 0:(Num_elem_x) * (Num_elem_y)] = Solution
        Solution_log_7[n, 0:(Num_elem_x) * (Num_elem_y)] = Solution
        Solution_log_8[n, 0:(Num_elem_x) * (Num_elem_y)] = Solution
        Solution_log_9[n, 0:(Num_elem_x) * (Num_elem_y)] = Solution
        Solution_log_10[n, 0:(Num_elem_x) * (Num_elem_y)] = Solution
        Solution_log_11[n, 0:(Num_elem_x) * (Num_elem_y)] = Solution
        Solution_log_12[n, 0:(Num_elem_x) * (Num_elem_y)] = Solution
        Solution_log_13[n, 0:(Num_elem_x) * (Num_elem_y)] = Solution


        fkls = np.zeros(Num_elem_x * Num_elem_y)
        for nn in range(0, ndim):
            fkls += np.sqrt(wlam[nn]) * vhat[:, nn] * yhat[n, nn]

            # Debug code used to visulaize the soucre fields
            #F = np.reshape(fkls, [nelem[0], nelem[1]])
            #F = (F + F ** 2) ** 2 + F
            # # Plotting
            #fig = plt.figure(figsize=(10, 8), tight_layout=True)
            #ax = fig.add_subplot(111, projection='3d')
            #ax.plot_surface(X, Y, F, cmap='viridis')
            #plt.title('Surface plot of a Source Field - ndim' + str(nn))
            #ax.view_init(elev=30, azim=45)
            #plt.show()

        for cp in range(0, len(cps)):
            numcp_x = cps[cp]
            numcp_y = cps[cp]
            numcp = numcp_x * numcp_y

            c_points_x = p_loc_x[np.round(np.linspace(0, p_loc_x.size - 1, numcp_x)).astype(int)]
            c_points_y = p_loc_y[np.round(np.linspace(0, p_loc_y.size - 1, numcp_y)).astype(int)]
            shift_x = np.tile(np.tile(np.repeat(gauss_legendre[0], numgp), [numcp, 1]), [Nbatch, 1]) * delta_x
            shift_y = np.tile(np.tile(np.tile(gauss_legendre[0], [1, numgp]), [numcp, 1]), [Nbatch, 1]) * delta_y
            x_loc_new = np.tile(
                np.tile(np.reshape(np.repeat(c_points_x, numgp ** 2), [numcp_x, numgp ** 2]), [numcp_y, 1]),
                [Nbatch, 1])
            y_loc_new = np.tile(
                np.reshape(np.repeat(np.repeat(c_points_y, numgp ** 2), numcp_x), [numcp_y * numcp_y, numgp ** 2]),
                [Nbatch, 1])

            x_loc = np.reshape(x_loc_new + shift_x, [Nbatch * numgp ** 2 * numcp, 1])
            y_loc = np.reshape(y_loc_new + shift_y, [Nbatch * numgp ** 2 * numcp, 1])

            x_loc = x_loc[0:numcp_x * numcp_y * numgp ** 2]
            y_loc = y_loc[0:numcp_x * numcp_y * numgp ** 2]
            d_x = np.linspace(coordinate_domain[0][0], coordinate_domain[0][1], nelem[0])[1]
            d_y = np.linspace(coordinate_domain[0][0], coordinate_domain[0][1], nelem[1])[1]
            index = 0
            s = np.zeros([numcp_x * numcp_y * numgp ** 2])
            for nn in range(numcp_x * numcp_y * numgp ** 2):
                ix = np.round(x_loc[index] / d_x).astype(int)
                iy = np.round(y_loc[index] / d_y).astype(int)
                iz = (Num_elem_x) * ix + iy

                # Important set source equation here must match FEM_initalize.py
                s[nn] = alpha * fkls[iz[0]] ** 6 + alpha * 2 * fkls[iz[0]] ** 4 + alpha * 3 * fkls[iz[0]] ** 2
                index = index + 1

            if cp == 0:
                Solution_log_0[n, (Num_elem_x) * (Num_elem_y):] = s
            elif cp == 1:
                Solution_log_1[n, (Num_elem_x) * (Num_elem_y):] = s
            elif cp == 2:
                Solution_log_2[n, (Num_elem_x) * (Num_elem_y):] = s
            elif cp == 3:
                Solution_log_3[n, (Num_elem_x) * (Num_elem_y):] = s
            elif cp == 4:
                Solution_log_4[n, (Num_elem_x) * (Num_elem_y):] = s
            elif cp == 5:
                Solution_log_5[n, (Num_elem_x) * (Num_elem_y):] = s
            elif cp == 6:
                Solution_log_6[n, (Num_elem_x) * (Num_elem_y):] = s
            elif cp == 7:
                Solution_log_7[n, (Num_elem_x) * (Num_elem_y):] = s
            elif cp == 8:
                Solution_log_8[n, (Num_elem_x) * (Num_elem_y):] = s
            elif cp == 9:
                Solution_log_9[n, (Num_elem_x) * (Num_elem_y):] = s
            elif cp == 10:
                Solution_log_10[n, (Num_elem_x) * (Num_elem_y):] = s
            elif cp == 11:
                Solution_log_11[n, (Num_elem_x) * (Num_elem_y):] = s
            elif cp == 12:
                Solution_log_12[n, (Num_elem_x) * (Num_elem_y):] = s
            elif cp == 13:
                Solution_log_13[n, (Num_elem_x) * (Num_elem_y):] = s

    for nn in range(np.min([Npt, 0])):
        solution = np.reshape(Solution_log_0[nn, 0:(Num_elem_x) * (Num_elem_y)], [Num_elem_x, Num_elem_y])
        X = np.outer(np.linspace(0, 1, Num_elem_x), np.ones(Num_elem_y))
        Y = np.outer(np.linspace(0, 1, Num_elem_y), np.ones(Num_elem_x)).T
        fig = plt.figure(figsize=(10, 8), tight_layout=True)
        ax = fig.add_subplot(111, projection='3d')
        ax.plot_surface(X, Y, solution, cmap=matplotlib.cm.coolwarm)
        plt.show()

    Solution_log_0 = np.concatenate([yhat, Solution_log_0], axis=1)
    Solution_log_1 = np.concatenate([yhat, Solution_log_1], axis=1)
    Solution_log_2 = np.concatenate([yhat, Solution_log_2], axis=1)
    Solution_log_3 = np.concatenate([yhat, Solution_log_3], axis=1)
    Solution_log_4 = np.concatenate([yhat, Solution_log_4], axis=1)
    Solution_log_5 = np.concatenate([yhat, Solution_log_5], axis=1)
    Solution_log_6 = np.concatenate([yhat, Solution_log_6], axis=1)
    Solution_log_7 = np.concatenate([yhat, Solution_log_7], axis=1)
    Solution_log_8 = np.concatenate([yhat, Solution_log_8], axis=1)
    Solution_log_9 = np.concatenate([yhat, Solution_log_9], axis=1)
    Solution_log_10 = np.concatenate([yhat, Solution_log_10], axis=1)
    Solution_log_11 = np.concatenate([yhat, Solution_log_11], axis=1)
    Solution_log_12 = np.concatenate([yhat, Solution_log_12], axis=1)
    Solution_log_13 = np.concatenate([yhat, Solution_log_13], axis=1)

    # Plot surface if desired
    #fig = plt.figure(figsize=(10, 7))
    #ax = fig.add_subplot(111, projection='3d')
    #z = np.reshape(Solution_log_5[0, 4+(Num_elem_x) * (Num_elem_y):],[y_loc.size,1])
    #sc = ax.scatter(x_loc, y_loc, z, c=z, cmap='viridis', marker='o')
    #plt.show()
    return Solution_log_0, Solution_log_1, Solution_log_2, Solution_log_3, Solution_log_4, Solution_log_5, Solution_log_6, Solution_log_7, Solution_log_8, Solution_log_9, Solution_log_10, Solution_log_11, Solution_log_12, Solution_log_13

# User defined variables:
p = '/Users/nwade/PycharmProjects/StochasticPINN/'
Dist = 2 # Set a distribution number
Level ='Extreme' # Adjust to increase the range of source field values
if Level == 'Extreme':
    Scale = 10
elif Level == 'High':
    Scale = 10
elif Level == 'Med':
    Scale = 5
elif Level == 'Low':
    Scale = 2

if not os.path.exists(p + 'FE_Data/Solution_data_' + str(int(Dist)) + '/' + Level):
    os.makedirs(p + 'FE_Data/Solution_data_' + str(int(Dist)) + '/' + Level)

Npt = 250 # Number of samples to geterate (max 256 to avoid crashing DolfinX)
ndim = 4
xi_min = -3
xi_max = 3
cps = [8,10,12,14,16,17,18,19,20,21,22,23,24,26] # Sets the number of collocation points for which training data is generated

x_l = float(0)
x_u = float(1)
y_l = float(0)
y_u = float(1)
Element_size = 0.02

# Integration parameters
IR_size = 4 * Element_size
ngp = 2

# Initialize variables
y_length = y_u - y_l
x_length = x_u - x_l
coordinate_domain = [[int(x_l), int(x_u)], [int(y_l), int(y_u)]]
nelem = [int(x_length / Element_size)+1, int(y_length / Element_size)+1]
numgp = 2
Alpha_Base = 10
alpha = Alpha_Base*Scale

Nbatch = Npt
nDofs = (nelem[0])*(nelem[1])
(yhat, wlam, vhat) = inputUncertaintyLHS(coordinate_domain, nelem, ndim, Npt, xi_min, xi_max)

(Solution_log_0,Solution_log_1,Solution_log_2,Solution_log_3,Solution_log_4,Solution_log_5,Solution_log_6,Solution_log_7,
 Solution_log_8,Solution_log_9,Solution_log_10,Solution_log_11,Solution_log_12,Solution_log_13) = \
    (GetFenicsSolution(coordinate_domain,nelem, Npt, numgp, Element_size, yhat, vhat, wlam, ndim, alpha, Dist, cps))

File_path = p + 'FE_Data/Solution_data_' + str(int(Dist)) + '/' + Level + '/Ndim_' + str(ndim) +'_CP_' + str(int(cps[0])) + '_data.txt'
with open(File_path, mode='a', newline='') as file:
    writer = csv.writer(file)
    for row in Solution_log_0:
        writer.writerow(row)

File_path = p + 'FE_Data/Solution_data_' + str(int(Dist)) + '/' + Level + '/Ndim_' + str(ndim) +'_CP_' + str(int(cps[1])) + '_data.txt'
with open(File_path, mode='a', newline='') as file:
    writer = csv.writer(file)
    for row in Solution_log_1:
        writer.writerow(row)

File_path = p + 'FE_Data/Solution_data_' + str(int(Dist)) + '/' + Level + '/Ndim_' + str(ndim) +'_CP_' + str(int(cps[2])) + '_data.txt'
with open(File_path, mode='a', newline='') as file:
    writer = csv.writer(file)
    for row in Solution_log_2:
        writer.writerow(row)


File_path = p + 'FE_Data/Solution_data_' + str(int(Dist)) + '/' + Level + '/Ndim_' + str(ndim) +'_CP_' + str(int(cps[3])) + '_data.txt'
with open(File_path, mode='a', newline='') as file:
    writer = csv.writer(file)
    for row in Solution_log_3:
        writer.writerow(row)

File_path = p + 'FE_Data/Solution_data_' + str(int(Dist)) + '/' + Level + '/Ndim_' + str(ndim) +'_CP_' + str(int(cps[4])) + '_data.txt'
with open(File_path, mode='a', newline='') as file:
    writer = csv.writer(file)
    for row in Solution_log_4:
        writer.writerow(row)

File_path = p + 'FE_Data/Solution_data_' + str(int(Dist)) + '/' + Level + '/Ndim_' + str(ndim) +'_CP_' + str(int(cps[5])) + '_data.txt'
with open(File_path, mode='a', newline='') as file:
    writer = csv.writer(file)
    for row in Solution_log_5:
        writer.writerow(row)

File_path = p + 'FE_Data/Solution_data_' + str(int(Dist)) + '/' + Level + '/Ndim_' + str(ndim) +'_CP_' + str(int(cps[6])) + '_data.txt'
with open(File_path, mode='a', newline='') as file:
    writer = csv.writer(file)
    for row in Solution_log_6:
        writer.writerow(row)

File_path = p + 'FE_Data/Solution_data_' + str(int(Dist)) + '/' + Level + '/Ndim_' + str(ndim) +'_CP_' + str(int(cps[7])) + '_data.txt'
with open(File_path, mode='a', newline='') as file:
    writer = csv.writer(file)
    for row in Solution_log_7:
        writer.writerow(row)

File_path = p + 'FE_Data/Solution_data_' + str(int(Dist)) + '/' + Level + '/Ndim_' + str(ndim) +'_CP_' + str(int(cps[8])) + '_data.txt'
with open(File_path, mode='a', newline='') as file:
    writer = csv.writer(file)
    for row in Solution_log_8:
        writer.writerow(row)

File_path = p + 'FE_Data/Solution_data_' + str(int(Dist)) + '/' + Level + '/Ndim_' + str(ndim) +'_CP_' + str(int(cps[9])) + '_data.txt'
with open(File_path, mode='a', newline='') as file:
    writer = csv.writer(file)
    for row in Solution_log_9:
        writer.writerow(row)

File_path = p + 'FE_Data/Solution_data_' + str(int(Dist)) + '/' + Level + '/Ndim_' + str(ndim) +'_CP_' + str(int(cps[10])) + '_data.txt'
with open(File_path, mode='a', newline='') as file:
    writer = csv.writer(file)
    for row in Solution_log_10:
        writer.writerow(row)

File_path = p + 'FE_Data/Solution_data_' + str(int(Dist)) + '/' + Level + '/Ndim_' + str(ndim) +'_CP_' + str(int(cps[11])) + '_data.txt'
with open(File_path, mode='a', newline='') as file:
    writer = csv.writer(file)
    for row in Solution_log_11:
        writer.writerow(row)

File_path = p + 'FE_Data/Solution_data_' + str(int(Dist)) + '/' + Level + '/Ndim_' + str(ndim) +'_CP_' + str(int(cps[12])) + '_data.txt'
with open(File_path, mode='a', newline='') as file:
    writer = csv.writer(file)
    for row in Solution_log_12:
        writer.writerow(row)

File_path = p + 'FE_Data/Solution_data_' + str(int(Dist)) + '/' + Level + '/Ndim_' + str(ndim) +'_CP_' + str(int(cps[13])) + '_data.txt'
with open(File_path, mode='a', newline='') as file:
    writer = csv.writer(file)
    for row in Solution_log_13:
        writer.writerow(row)

File_path = p + 'FE_Data/Solution_data_' + str(int(Dist)) + '/' + Level
np.savetxt(File_path + '/Y_hat.txt', yhat, fmt="%f", delimiter=",")
np.savetxt(File_path + '/V_hat.txt', vhat, fmt="%f", delimiter=",")
np.savetxt(File_path + '/W_lam.txt', wlam, fmt="%f", delimiter=",")
