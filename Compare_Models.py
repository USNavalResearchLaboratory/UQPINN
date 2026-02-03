#!/usr/bin/env python3
import numpy as np
import timeit
import os
import sys
import tensorflow as tf
from tensorflow import keras
from tensorflow.python.ops.numpy_ops import np_config
from tensorflow.keras.models import load_model
from matplotlib import pyplot as plt
import matplotlib
import scipy
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import matplotlib.gridspec as gridspec
from numpy.polynomial.polynomial import Polynomial
import re

sys.path.append('/Users/nwade/PycharmProjects/StochasticPINN')

def read_trial_data(file_path):
    trial_dict = {}

    # Read the file and populate the dictionary
    with open(file_path, 'r') as file:
        for line in file:
            trial_name, trial_type = line.strip().split(', ')
            trial_dict[trial_name] = trial_type

    return trial_dict


def get_trial_types(trial_numbers, trial_dict):
    results = {}
    for trial in trial_numbers:
        trial_key = f"Trial_{trial}"
        if trial_key in trial_dict:
            results[trial_key] = trial_dict[trial_key]
        else:
            results[trial_key] = 'Not Found'

    return results

def read_parameters_from_file(filename):
    with open(filename, 'r') as file:
        for line in file:
            line = line.strip()
            if line:
                key, value = line.split(': ')
                # Convert numeric values to appropriate types (int or float)
                try:
                    value = int(value)
                except ValueError:
                    try:
                        value = float(value)
                    except ValueError:
                        pass  # Leave value as string if conversion fails
                # Assign value to variable named according to key
                globals()[key.replace(' ', '_')] = value

def get_weight_npt(filename, n):
    with open(filename, 'r') as file:
        for line in file:
            if "Npt: " + str(n) in line:
                # Split the line by commas and extract the part with "Weight"
                parts = line.split(',')
                for part in parts:
                    if "Weight:" in part:
                        weight = float(part.split(':')[1].strip())
                        return weight
    return None  # Return None if Npt: 10 is not found


def read_trial_names(filename):
    with open(filename, 'r') as file:
        # Read each line and strip any extra whitespace
        names = [line.strip() for line in file]
    return names


def load_model_data(File_path, solution_data):
    read_parameters_from_file(File_path + '/Trial_parameters.txt')
    B_w = Boundary_Weight
    Num_bc_points = Boundary_Points
    num_train = Npt
    num_test = 2000 - num_train
    num_dim = 4
    num_Dofs = 51 ** 2
    coordinate_domain = [[0, 1], [0, 1]]

    File = File_path + '/2DHeat_error_history.txt'
    iterations = []
    Times = []
    L2_errors = []
    Max_errors = []
    with open(File, 'r') as file:
        for line in file:
            if line.startswith('It:'):
                parts = line.split(',')
                # Extract Iteration number
                iteration = int(parts[0].split(':')[1].strip())
                iterations.append(iteration)

                # Extract Time
                Time = float(parts[5].split(':')[1].strip())
                Times.append(Time)

                # Extract L2_Error
                l2_part = parts[2].strip()
                L2_error = float(l2_part.split(':')[1].strip())
                L2_errors.append(L2_error)

                # Extract Max_Error
                max_part = parts[3].strip()
                Max_error = float(max_part.split(':')[1].strip())
                Max_errors.append(Max_error)

    Model_location = File_path + '/Model_history/2DHeat_model.h5'

    Input_dict = {}
    Input_dict['Model_loc'] = Model_location
    Input_dict['Coordinate_domain'] = coordinate_domain
    Input_dict['Network'] = Network_Structure
    Input_dict['num_dim'] = num_dim
    Input_dict['Num_bc_points'] = Num_bc_points
    Input_dict['B_w'] = B_w
    Input_dict['Start'] = Start_Number

    Model = SC_Heat_2D(Input_dict)
    ## CREATE INDIVIDUAL SOLUTION FEILD PLOTS
    num_inputs = num_train + num_test
    u_pred = np.zeros([num_inputs, num_Dofs])
    for n in range(0, num_Dofs):
        temp_input = tf.convert_to_tensor(
            np.append(solution_data[:, 0:num_dim], np.ones([num_inputs, 1]) * Model.FEA_Mesh[n, :], 1))
        u_pred[:, n] = np.array(Model.predict_u(temp_input))[:, 0]

    FE_sol = solution_data[:, num_dim:num_Dofs + num_dim]
    error_uFE = np.zeros(num_inputs)
    l8_error_uFE = np.zeros(num_inputs)
    Temps= np.zeros(num_inputs)
    l2_error = np.zeros(num_inputs)
    for n in range(0, num_inputs):
        error_uFE[n] = np.max(abs(FE_sol[n, :] - u_pred[n, :]))
        Temps[n] = np.max(FE_sol[n, :])
        l2_error[n] = np.linalg.norm(FE_sol[n, :] - u_pred[n, :]) / np.linalg.norm(FE_sol[n, :])
        l8_error_uFE[n] = np.linalg.norm(FE_sol[n, :] - u_pred[n, :], ord=8) / np.linalg.norm(FE_sol[n, :], ord=8)

    error_trained_max = np.max(error_uFE[Start_Number-1:Start_Number-1+num_train])
    error_test_max = np.max(error_uFE[499:-1])
    error_trained = error_uFE[Start_Number-1:Start_Number-1+num_train]
    error_test = error_uFE[499:-1]
    error_test_L8 = l8_error_uFE[499:-1]
    train_temps = Temps[0:200]
    test_temps = Temps[499:-1]
    FE_max = np.max(FE_sol[Start_Number-1:Start_Number-1+num_train, :], axis=1)

    return (iterations, Times, L2_errors , Max_errors, error_trained_max, error_test_max, FE_max, error_trained, error_test, train_temps, test_temps, error_test_L8)


class SC_Heat_2D():
    def __init__(self, input_dict):
        self.model_loc = input_dict['Model_loc']
        self.coords_dom = input_dict['Coordinate_domain']
        model = tf.keras.models.load_model(self.model_loc, compile=False)
        self.lr_schedule = keras.optimizers.schedules.ExponentialDecay(
            initial_learning_rate=0.002,
            decay_steps=500, decay_rate=0.985, staircase=True)
        self.optimizer = tf.keras.optimizers.Adam(learning_rate=self.lr_schedule)
        self.lossFunc = tf.keras.losses.MeanSquaredError()
        model.compile(optimizer=self.optimizer, loss=self.lossFunc)
        #self.model = tf.keras.models.load_model(self.model_loc, compile=False)
        self.Model = model
        self.ndim = input_dict['num_dim']
        self.Network = input_dict['Network']
        self.numcp_x = 24
        self.numcp_y = 24
        self.numcp = self.numcp_y * self.numcp_x
        self.numgp = 2
        self.Nbatch = 1
        self.B_w = input_dict['B_w']
        self.num_bc_points = input_dict['Num_bc_points']
        self.totalpoints = self.Nbatch * self.numcp * self.numgp ** 2
        self.gauss_legendre = np.polynomial.legendre.leggauss(self.numgp)

        x_l = float(0)
        x_u = float(1)
        y_l = float(0)
        y_u = float(1)
        self.Element_size = 0.02

        y_length = y_u - y_l
        x_length = x_u - x_l
        self.nelem = [int(x_length / self.Element_size), int(y_length / self.Element_size)]
        self.nDofs = (self.nelem[0] + 1) * (self.nelem[1] + 1)

        if self.numgp == 1:
            self.gp_weights = tf.transpose(tf.tile([tf.cast(self.gauss_legendre[1], dtype=tf.float32)],
                                                   [1, self.Nbatch * self.numcp]))
        else:
            self.gp_weights = tf.transpose(tf.tile([tf.cast(tf.repeat(self.gauss_legendre[1], 2, axis=0),
                                                            dtype=tf.float32)], [1, self.Nbatch * self.numcp]))
        self.computeIntegrationRegionVectors()
        xr = tf.cast(tf.reshape(tf.linspace(self.coords_dom[0][0], self.coords_dom[0][1], self.num_bc_points),
                                [self.num_bc_points, 1]),
                     dtype=tf.float32)
        yr = tf.cast(tf.reshape(tf.linspace(self.coords_dom[1][0], self.coords_dom[1][1], self.num_bc_points),
                                [self.num_bc_points, 1]),
                     dtype=tf.float32)
        xmin = tf.cast(tf.ones([self.num_bc_points, 1]) * self.coords_dom[0][0], dtype=tf.float32)
        ymin = tf.cast(tf.ones([self.num_bc_points, 1]) * self.coords_dom[1][0], dtype=tf.float32)
        xmax = tf.cast(tf.ones([self.num_bc_points, 1]) * self.coords_dom[0][1], dtype=tf.float32)
        ymax = tf.cast(tf.ones([self.num_bc_points, 1]) * self.coords_dom[1][1], dtype=tf.float32)
        self.xi_0 = tf.tile(tf.concat([xr, xmin, xr, xmax], axis=0), [self.Nbatch, 1])
        self.yi_0 = tf.tile(tf.concat([ymin, yr, ymax, yr], axis=0), [self.Nbatch, 1])


        data_loc_x = np.reshape(
            np.linspace(self.coords_dom[0][0], self.coords_dom[0][1], 51, dtype=np.float32),[51, 1])
        data_loc_y = np.reshape(
            np.linspace(self.coords_dom[1][0], self.coords_dom[1][1], 51, dtype=np.float32),[51, 1])
        self.FEA_Mesh = np.zeros([(51) * (51), 2], dtype=np.float32)

        index = 0
        for nx in range(51):
            for ny in range(51):
                self.FEA_Mesh[index, 0] = data_loc_x[nx, 0]
                self.FEA_Mesh[index, 1] = data_loc_y[ny, 0]
                index = index + 1

    def computeIntegrationRegionVectors(self):
        p_loc_x = np.linspace(self.coords_dom[0][0], self.coords_dom[0][1], self.nelem[0] + 1)[1:-2] + 0.02 / 2
        p_loc_y = np.linspace(self.coords_dom[1][0], self.coords_dom[1][1], self.nelem[1] + 1)[1:-2] + 0.02 / 2

        self.c_points_x = p_loc_x[np.round(np.linspace(0, p_loc_x.size - 1, self.numcp_x)).astype(int)]
        self.c_points_y = p_loc_y[np.round(np.linspace(0, p_loc_y.size - 1, self.numcp_x)).astype(int)]

        # self.c_points_x = np.linspace(self.coords_dom[0][0], self.coords_dom[0][1], self.numcp_x+2)[1:-1]
        # self.c_points_y = np.linspace(self.coords_dom[1][0], self.coords_dom[1][1], self.numcp_y+2)[1:-1]
        # self.c_points_x += (self.c_points_x[2] - self.c_points_x[1]) / 2
        # self.c_points_y += (self.c_points_y[2] - self.c_points_y[1]) / 2
        if self.numgp == 2:
            # self.delta_x = ((self.c_points_x[2] - self.c_points_x[1]) / 2) / self.gauss_legendre[0][1]
            # self.delta_y = ((self.c_points_x[2] - self.c_points_x[1]) / 2) / self.gauss_legendre[0][1]
            self.delta_x = self.Element_size / 2 / self.gauss_legendre[0][1]
            self.delta_y = self.Element_size / 2 / self.gauss_legendre[0][1]
        if self.numgp == 1:
            self.delta_x = ((self.c_points_x[2] - self.c_points_x[1]) / 2)
            self.delta_y = ((self.c_points_x[2] - self.c_points_x[1]) / 2)

        xa = self.c_points_x[0] - self.delta_x
        xb = self.c_points_x[0] + self.delta_x
        ya = self.c_points_y[0] - self.delta_y
        yb = self.c_points_y[0] + self.delta_y
        cpx = xa + self.delta_x
        cpy = ya + self.delta_y

        # self.c_points_x = self.c_points_x[np.linspace(0, self.nelem[0]-4, self.numcp_x).astype(int)]
        # self.c_points_y = self.c_points_y[np.linspace(0, self.nelem[0]-4, self.numcp_y).astype(int)]

        self.ir_loc = np.zeros([2, self.numcp_x, self.numcp_y])
        for n in range(self.numcp_x):
            for nn in range(self.numcp_x):
                self.ir_loc[0, n, nn] = self.c_points_x[n]
                self.ir_loc[1, n, nn] = self.c_points_x[nn]

        shift_x = np.tile(np.tile(np.repeat(self.gauss_legendre[0], self.numgp), [self.numcp, 1]),
                          [self.Nbatch, 1]) * self.delta_x
        shift_y = np.tile(np.tile(np.tile(self.gauss_legendre[0], [1, self.numgp]), [self.numcp, 1]),
                          [self.Nbatch, 1]) * self.delta_y
        x_loc_new = np.tile(
            np.tile(np.reshape(np.repeat(self.c_points_x, self.numgp ** 2), [self.numcp_x, self.numgp ** 2]),
                    [self.numcp_y, 1]), [self.Nbatch, 1])
        y_loc_new = np.tile(np.reshape(np.repeat(np.repeat(self.c_points_y, self.numgp ** 2), self.numcp_x),
                                       [self.numcp_y * self.numcp_x, self.numgp ** 2]), [self.Nbatch, 1])

        self.x_loc = np.reshape(x_loc_new + shift_x, [self.Nbatch * self.numgp ** 2 * self.numcp, 1])
        self.y_loc = np.reshape(y_loc_new + shift_y, [self.Nbatch * self.numgp ** 2 * self.numcp, 1])

        self.x_loc_batch = np.reshape(np.repeat(np.tile(self.c_points_x, self.numcp_y), self.Nbatch),
                                      [self.numcp * self.Nbatch, 1])
        self.y_loc_batch = np.reshape(np.repeat(np.repeat(self.c_points_y, self.numcp_x), self.Nbatch),
                                      [self.numcp * self.Nbatch, 1])

        # Build the test function vectors
        gauss_loc_2d = []
        gauss_weights_2d = []
        for n in range(self.numgp):
            for nn in range(self.numgp):
                gauss_loc_2d.append([self.gauss_legendre[0][n], self.gauss_legendre[0][nn]])
                gauss_weights_2d.append([self.gauss_legendre[1][n], self.gauss_legendre[1][nn]])

        w = np.zeros(self.numgp ** 2)
        dwdx = np.zeros(self.numgp ** 2)
        dwdy = np.zeros(self.numgp ** 2)
        for n in range(self.numgp ** 2):
            x = cpx + gauss_loc_2d[n][0] * self.delta_x
            y = cpy + gauss_loc_2d[n][1] * self.delta_y

            if self.numgp == 2:
                # Original test function for 2 gp
                w[n] = (x - xa) ** 2 * (x - xb) ** 2 * (y - ya) ** 2 * (y - yb) ** 2 / (
                        (-xa / 2 + xb / 2) ** 4 * (-ya / 2 + yb / 2) ** 4)
                dwdx[n] = (x - xa) ** 2 * (2 * x - 2 * xb) * (y - ya) ** 2 * (y - yb) ** 2 / (
                        (-xa / 2 + xb / 2) ** 4 * (-ya / 2 + yb / 2) ** 4) + \
                          (x - xb) ** 2 * (2 * x - 2 * xa) * (y - ya) ** 2 * (y - yb) ** 2 / (
                                  (-xa / 2 + xb / 2) ** 4 * (-ya / 2 + yb / 2) ** 4)
                dwdy[n] = (x - xa) ** 2 * (x - xb) ** 2 * (y - ya) ** 2 * (2 * y - 2 * yb) / (
                        (-xa / 2 + xb / 2) ** 4 * (-ya / 2 + yb / 2) ** 4) + \
                          (x - xa) ** 2 * (x - xb) ** 2 * (y - yb) ** 2 * (2 * y - 2 * ya) / (
                                  (-xa / 2 + xb / 2) ** 4 * (-ya / 2 + yb / 2) ** 4)

            if self.numgp == 1:
                # Original test function for 2 gp
                w[n] = (x - xa) ** 2 * (x - xb) ** 3 * (y - ya) ** 3 * (y - yb) ** 2 / (
                        (-xa / 2 + xb / 2) ** 5 * (-ya / 2 + yb / 2) ** 5)
                dwdx[n] = 3 * (x - xa) ** 2 * (x - xb) ** 2 * (y - ya) ** 3 * (y - yb) ** 2 / (
                        (-xa / 2 + xb / 2) ** 5 * (-ya / 2 + yb / 2) ** 5) + \
                          (x - xb) ** 3 * (2 * x - 2 * xa) * (y - ya) ** 3 * (y - yb) ** 2 / (
                                  (-xa / 2 + xb / 2) ** 5 * (-ya / 2 + yb / 2) ** 5)
                dwdy[n] = (x - xa) ** 2 * (x - xb) ** 3 * (y - ya) ** 3 * (2 * y - 2 * yb) / (
                        (-xa / 2 + xb / 2) ** 5 * (-ya / 2 + yb / 2) ** 5) + \
                          3 * (x - xa) ** 2 * (x - xb) ** 3 * (y - ya) ** 2 * (y - yb) ** 2 / (
                                  (-xa / 2 + xb / 2) ** 5 * (-ya / 2 + yb / 2) ** 5)

        self.w = tf.reshape(tf.cast(np.tile(np.tile(w, self.numcp), self.Nbatch), dtype=tf.float32),
                            [self.totalpoints, 1])
        self.dvdx = tf.reshape(tf.cast(np.tile(np.tile(dwdx, self.numcp), self.Nbatch), dtype=tf.float32),
                               [self.totalpoints, 1])
        self.dvdy = tf.reshape(tf.cast(np.tile(np.tile(dwdy, self.numcp), self.Nbatch), dtype=tf.float32),
                               [self.totalpoints, 1])

        return

    @tf.function
    def predict_u(self, input):
        if self.Network == 'Deep':
            u = self.Model([input[:, 0:self.ndim], input[:, self.ndim:self.ndim + 2]])
        else:
            u = self.Model(input)
        return u

    @tf.function
    def net_predict_r(self, xi, fkls):
        with tf.GradientTape() as gp1:
            gp1.watch(xi)
            u = self.predict_u(xi)

        grad_u = gp1.gradient(u, xi)
        dUnn_dx = tf.gather(grad_u, [self.ndim], axis=1)
        dUnn_dy = tf.gather(grad_u, [self.ndim + 1], axis=1)

        s = tf.cast(tf.reshape(fkls, [self.Nbatch * self.numcp * self.numgp ** 2, 1]), dtype=tf.float32)
        k = tf.ones([tf.size(dUnn_dx), 1]) * 100
        residual = 0.5 * ((k * self.dvdx * dUnn_dx) + (k * self.dvdy * dUnn_dy)) - (s * self.w)
        return residual

if __name__ == '__main__':
    Folder = 'Paper_Data'
    Trials = np.array([8,17,31])

    trial_dict = read_trial_data('/Users/nwade/PycharmProjects/StochasticPINN/Trial_names.txt')

    File_path = '/Users/nwade/PycharmProjects/StochasticPINN/' + Folder + '/Trial_' + str(int(Trials[0]))
    read_parameters_from_file(File_path + '/Trial_parameters.txt')
    solution_data = np.loadtxt('/Users/nwade/PycharmProjects/StochasticPINN/FE_Data/Solution_data_' + str(
        int(Distribution)) + '/' + Level + '/Ndim_4_CP_12_data.txt',
                               delimiter=',')

    Itr = []
    Time = []
    L2 = []
    Max = []
    Trained_max = []
    Test_max = []
    Trained = []
    Test = []
    Test_L8 = []
    Test_temps = []
    Train_temps = []
    FE_max = []
    Trained_points = []

    m = float(0)
    for n in range(Trials.size):
        File_path = '/Users/nwade/PycharmProjects/StochasticPINN/' + Folder + '/Trial_' + str(int(Trials[n]))
        (iterations, Times, L2_errors, Max_errors, error_trained_max, error_test_max, fe_max, error_trained, error_test, train_temps, test_temps, error_L8) = load_model_data(File_path, solution_data)
        Itr.append(np.array(iterations))
        Time.append(np.array(Times))
        L2.append(np.array(L2_errors))
        Max.append(np.array(Max_errors))
        Trained_max.append(np.array(error_trained_max))
        Trained.append(np.array(error_trained))
        Test_max.append(np.array(error_test_max))
        Test.append(np.array(error_test))
        Test_L8.append(np.array(error_L8))
        Test_temps.append(np.array(test_temps))
        Train_temps.append(np.array(train_temps))
        FE_max.append(np.array(fe_max))
        m = np.max([m, np.max(error_trained_max) * 1.05])

    Trial_Total_Weighted_Losses = [[] for _ in Trials]
    Trial_Weighted_Losses = [[] for _ in Trials]# One list per trial
    Saved_Weights = [[] for _ in Trials]
    Epochs = list(range(1000, 75001, 1000))

    for epoch in Epochs:
        for idx, trial in enumerate(Trials):
            # Construct path to epoch file
            file_path = f'/Users/nwade/PycharmProjects/StochasticPINN/{Folder}/Trial_{int(trial)}/Residual_history/Res_history_epoch_{epoch:.1f}.txt'

            if not os.path.isfile(file_path):
                print(f"Missing: {file_path}")
                Trial_Total_Weighted_Losses[idx].append(np.nan)
                continue

            with open(file_path, 'r') as file:
                lines = file.readlines()

            residuals = []
            boundaries = []
            weights = []
            b_weights = []
            weights_saved = []

            for line in lines:
                match_residual = re.search(r'Residual:\s*([\d\.\+eE-]+)', line)
                match_boundary = re.search(r'Boundary:\s*([\d\.\+eE-]+)', line)
                match_weight = re.search(r'Weight:\s*([\d\.\+eE-]+)', line)
                match_b_weight = re.search(r'B_Weight:\s*([\d\.\+eE-]+)', line)

                if match_residual and match_boundary and match_weight and match_b_weight:
                    residual = float(match_residual.group(1))
                    boundary = float(match_boundary.group(1))
                    weight = float(match_weight.group(1))
                    b_weight = float(match_b_weight.group(1))

                    weighted_r = weight * residual
                    weighted_b = b_weight * boundary
                    total_loss = weighted_r + weighted_b
                    residuals.append(total_loss)
                    weights_saved.append(weight)

            total_epoch_loss = np.sum(residuals)
            Trial_Total_Weighted_Losses[idx].append(total_epoch_loss)

            if epoch == 50000:
                Trial_Weighted_Losses[idx].append(residuals)
                Saved_Weights[idx].append(weights_saved)


    # Convert to arrays
    Trial_Total_Weighted_Losses = [np.array(losses) for losses in Trial_Total_Weighted_Losses]
    weights = np.array(Saved_Weights[1][0])
    errors = np.array(Trained[1])
    temperatures = np.max(solution_data[0:200, 4:2605], axis=1)
    #
    # # --- Plot 1: Weights vs. Error ---
    #plt.figure(figsize=(10, 5))
    #plt.scatter(weights, errors, color='blue')
    #plt.xlabel('Sample\'s Weight', fontsize=16)
    #plt.ylabel('Maximum Per-Sample Error (MPSE)', fontsize=16)
    #plt.title('Scatter Plot: Weights vs. Error')
    #plt.grid(True)
    #plt.tight_layout()
    #plt.show()
    #
    # # --- Plot 2: Weights vs. Temperature ---
    #plt.figure(figsize=(10, 5))
    #plt.scatter(weights, temperatures, color='green')
    #plt.xlabel('Sample\'s Weight', fontsize=16)
    #plt.ylabel('Sample Maximum Temperature', fontsize=16)
    #plt.title('Scatter Plot: Weights vs. Temperature')
    #plt.grid(True)
    #plt.tight_layout()
    #plt.show()
    #
    # Temperatures = np.max(solution_data[0:200, 4:2605], axis=1)
    # Error_1 = Trained[0]
    # Error_2 = Trained[1]
    # sorted_indices_1 = np.argsort(Error_1)
    # sorted_indices_2 = np.argsort(Error_2)
    # sorted_error_1 = Error_1[sorted_indices_1]
    # sorted_error_2 = Error_2[sorted_indices_2]
    # sorted_losses_model_0 = np.array(Trial_Weighted_Losses[0])[0][sorted_indices_1]
    # sorted_losses_model_1 = np.array(Trial_Weighted_Losses[1])[0][sorted_indices_2]
    #
    # # Compute CDF (normalized cumulative sum)
    # cdf_model_0 = np.cumsum(sorted_losses_model_0)
    # cdf_model_1 = np.cumsum(sorted_losses_model_1)
    #
    # # Plot
    # plt.figure(figsize=(10, 6))
    # plt.plot(sorted_error_1, cdf_model_0, label='Model A CDF', marker='o')
    # plt.plot(sorted_error_2, cdf_model_1, label='Model B CDF', marker='s')
    #
    # plt.xlabel('Maximum Temperature')
    # plt.ylabel('Cumulative % of Total Weighted Loss')
    # plt.title('CDF of Total Weighted Loss vs. Temperature')
    # plt.grid(True)
    # plt.legend()
    # plt.tight_layout()
    # plt.show()

    # Plotting
    plt.figure(figsize=(10, 6))
    for idx, trial_loss in enumerate(Trial_Total_Weighted_Losses):
        plt.plot(Epochs, trial_loss, label=f'Trial {Trials[idx]}')

    plt.xlabel("Epoch")
    plt.ylabel("Total Weighted Loss")
    plt.title("Total Weighted Loss vs. Epoch")
    plt.legend()
    plt.yscale('log')
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    colors = ['blue', 'green', 'red', 'purple', 'orange']

    plt.figure()
    for n in range(Trials.size):
        plt.plot(Itr[n], L2[n], label=trial_dict[Folder + '/Trial_' + str(Trials[n])], color=colors[n])
    plt.legend()
    plt.yscale('log')
    plt.title('L2 Error Convergence')
    plt.xlabel('Epoch')
    plt.ylabel('L2 Error')
    plt.show()

    plt.figure()
    for n in range(Trials.size):
        plt.plot(Itr[n][0:75], Max[n][0:75], label=trial_dict[Folder + '/Trial_' + str(Trials[n])], color=colors[n])
    plt.legend()
    #plt.title('Maximum Model Error Convergence')
    plt.xlabel('Epoch')
    plt.ylabel('Maximum Error (ME)')
    plt.show()

    # Create main figure and axis
    fig, ax = plt.subplots(figsize=(10, 6))

    # --- Main plot: Max Error vs. Epoch ---
    for n in range(Trials.size):
        ax.plot(Itr[n], Max[n], label=trial_dict[Folder + '/Trial_' + str(Trials[n])], color=colors[n])
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Maximum Error (ME)')

    # --- Inset plot: Max Error vs. Time ---
    # Place inset manually with bbox_to_anchor in Axes coordinates (x0, y0, width, height)
    ax_inset = inset_axes(
        ax,
        width=5, height=3.0,  # width and height in inches
        bbox_to_anchor=(0.4, 0.35, 5, 3.0),  # (x0, y0, width, height)
        bbox_transform=ax.transAxes,
        loc='lower left'
    )

    for n in range(Trials.size):
        ax_inset.plot(Time[n], Max[n], color=colors[n])

    ax_inset.set_xlabel('Time (s)', fontsize=8)
    ax_inset.set_ylabel('$ME$', fontsize=8)
    ax_inset.tick_params(labelsize=8)

    # Label just above inset
    ax_inset.text(0.4, 0.85, "II) $M_E$ vs. Time", transform=ax_inset.transAxes, fontsize=10)

    # --- Legend inside top center ---
    handles, labels = ax.get_legend_handles_labels()
    legend = ax.legend(
        handles, labels,
        loc='upper center',
        bbox_to_anchor=(0.5, 1.0),
        ncol=len(labels),
        frameon=True,
        fontsize=9
    )
    # Make legend frame black
    legend.get_frame().set_edgecolor('black')
    legend.get_frame().set_linewidth(1.5)

    plt.tight_layout()
    plt.show()

    num_models = Trials.size
    colors = ["blue", "green", "red", "purple"]

    # --- Compute dynamic x-axis limits ---
    train_max = max(max(t) for t in Trained)
    test_max = max(max(t) for t in Test)
    train_xlim = (0, np.ceil(train_max * 1.05))
    test_xlim = (0, np.ceil(test_max * 1.05))

    # --- Plotting ---
    fig = plt.figure(figsize=(3 * num_models, 8))
    gs = gridspec.GridSpec(2, num_models, height_ratios=[1, 1])

    # --- Training Data ---
    for i in range(num_models):
        ax = plt.subplot(gs[0, i])
        ax.hist(Trained[i], bins=10, color=colors[i], edgecolor='black')
        ax.set_xlim(train_xlim)
        ax.set_title(trial_dict[Folder + '/Trial_' + str(Trials[i])])
        ax.set_xlabel("Maximum Per-Sample Error", fontsize=10)
        ax.set_ylabel("Count", fontsize=10)

        # Compute statistics
        mean_error = np.mean(Trained[i])
        median_error = np.median(Trained[i])
        max_error = np.max(Trained[i])

        # Place annotation in top right corner
        ax_ylim = ax.get_ylim()
        ax.text(train_xlim[1] * 0.475, ax_ylim[1] * 0.775,
                f"Max: {max_error:.2f}\nMean: {mean_error:.2f}\nMedian: {median_error:.2f}",
                fontsize=10, bbox=dict(facecolor='white', edgecolor='black', boxstyle='round,pad=0.3'))

        if i == 0:
            ax.text(-0.3 * train_xlim[1], ax_ylim[1] * 1.1,
                    "I) Training Data", fontsize=12, fontweight='bold')

    # --- Test Data ---
    combined_test_data = np.concatenate(Test)
    shared_bins = np.histogram_bin_edges(combined_test_data, bins=15)

    for i in range(num_models):
        ax = plt.subplot(gs[1, i])
        ax.hist(Test[i], bins=shared_bins, color=colors[i], edgecolor='black')
        ax.set_xlim(test_xlim)
        ax.set_xlabel("Maximum Per-Sample Error", fontsize=10)
        ax.set_ylabel("Count", fontsize=10)

        # P90 Inset
        axins = ax.inset_axes([0.425, 0.375, 0.5, 0.5])
        sorted_errors = np.sort(Test[i])
        p90_cutoff = np.percentile(sorted_errors, 90)
        tail_errors = sorted_errors[sorted_errors > p90_cutoff]
        tail_bins = np.histogram_bin_edges(tail_errors, bins=10)
        axins.hist(tail_errors, bins=tail_bins, color=colors[i], edgecolor='black')
        axins.set_title(r"Detail of $P_{90}$", fontsize=10)
        axins.tick_params(labelsize=10)

        if i == 0:
            ax.text(-0.3 * test_xlim[1], ax.get_ylim()[1] * 1.1,
                    "II) Test Data", fontsize=12, fontweight='bold')

    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(7, 5))
    for i in range(len(Test)):
        errors = Test[i]
        plt.scatter(
            Test_temps[i],
            errors,
            color=colors[i % len(colors)],
            s=40,
            label=trial_dict[Folder + '/Trial_' + str(Trials[i])]
        )

    plt.xlabel("Max Temperature [K]")
    plt.ylabel('Max Per-Sample Error (MPSE)')
    #plt.title("MPSE vs. Sample's Maximum Temperature")
    plt.legend()
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(7, 5))
    for i in range(len(Test)):
        errors = Test_L8[i]
        plt.scatter(
            Test_temps[i],
            errors,
            color=colors[i % len(colors)],
            s=40,
            label=trial_dict[Folder + '/Trial_' + str(Trials[i])]
        )

    plt.xlabel("Max Temperature [K]")
    plt.ylabel('L8 Norm')
    #plt.title("L8 vs. Sample's Maximum Temperature")
    plt.legend()
    plt.tight_layout()
    plt.savefig("my_figure.pdf", format='pdf')
    plt.show()
