#!/usr/bin/env python3
import numpy as np
import sys
import tensorflow as tf
from tensorflow import keras
from matplotlib import pyplot as plt
import matplotlib
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import matplotlib.patches as mpatches
from scipy.spatial import ConvexHull, Delaunay
from scipy.optimize import minimize
import os


def find_closest_point_on_hull(point: np.ndarray, hull: ConvexHull) -> tuple[np.ndarray, float]:
    """
    Find the closest point on a convex hull to a given point and the distance.

    Args:
        point: The point to which the closest point on the hull is to be found.
        hull: A scipy.spatial.ConvexHull object.

    Returns:
        A tuple containing:
        - The coordinates of the closest point on the hull.
        - The distance from the given point to the closest point on the hull.
    """
    # 1. Check if the point is inside the hull using the hull's equations.
    if np.all(np.dot(hull.equations[:, :-1], point) + hull.equations[:, -1] <= 1e-12):
        return point, 0.0

    # 2. If outside, iterate through each facet to find the closest point.
    min_dist_sq = np.inf
    closest_point_on_hull = None

    for simplex_indices in hull.simplices:
        facet_vertices = hull.points[simplex_indices]
        n_vertices = facet_vertices.shape[0]

        # Objective function: minimize the squared distance to a point in the facet
        def objective(w):
            x = np.dot(facet_vertices.T, w)
            return np.sum((point - x) ** 2)

        # Constraints: weights must sum to 1 and be non-negative
        constraints = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1})
        bounds = [(0, None) for _ in range(n_vertices)]
        w_init = np.full(n_vertices, 1 / n_vertices)

        # Solve the optimization problem
        result = minimize(objective, w_init, bounds=bounds, constraints=constraints)

        if result.fun < min_dist_sq:
            min_dist_sq = result.fun
            w_opt = result.x
            closest_point_on_hull = np.dot(facet_vertices.T, w_opt)

    distance = np.sqrt(min_dist_sq)
    return closest_point_on_hull, distance

sys.path.append('/Users/nwade/PycharmProjects/StochasticPINN')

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
    return None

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
        self.Model = model
        self.ndim = num_dim
        self.Network = Network
        self.numcp_x = 24
        self.numcp_y = 24
        self.numcp = self.numcp_y * self.numcp_x
        self.numgp = 2
        self.Nbatch = 1
        self.B_w = Input_dict['B_w']
        self.num_bc_points = Input_dict['Boundary_Points']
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

def generate_model_solutions(solution_data, Model):
    # Evaluate model on training and testing data
    u_pred = np.zeros([num_inputs, num_Dofs])
    boundary = np.zeros([num_Dofs], dtype=bool)
    for n in range(0, num_Dofs):
        temp_input = tf.convert_to_tensor(
            np.append(solution_data[:, 0:num_dim], np.ones([num_inputs, 1]) * Model.FEA_Mesh[n, :], 1))
        u_pred[:, n] = np.array(Model.predict_u(temp_input))[:, 0]
        if np.any((Model.FEA_Mesh[n, :] == 0) | (Model.FEA_Mesh[n, :] == 1)):
            boundary[n] = True

    FE_sol = solution_data[:, num_dim:num_Dofs + num_dim]
    error_uFE = np.zeros(num_inputs)
    l2_error_uFE = np.zeros(num_inputs)
    l4_error_uFE = np.zeros(num_inputs)
    l8_error_uFE = np.zeros(num_inputs)
    max_temp = np.zeros(num_inputs)
    boundary_flag = np.zeros(num_inputs, dtype=bool)
    for n in range(0, num_inputs):
        max_temp[n] = np.max(np.max(FE_sol[n, :]))
        error_uFE[n] = np.max(abs(FE_sol[n, :] - u_pred[n, :]))
        l2_error_uFE[n] = np.linalg.norm(FE_sol[n, :] - u_pred[n, :]) / np.linalg.norm(FE_sol[n, :])
        l4_error_uFE[n] = np.linalg.norm(FE_sol[n, :] - u_pred[n, :], ord=4) / np.linalg.norm(FE_sol[n, :], ord=4)
        l8_error_uFE[n] = np.linalg.norm(FE_sol[n, :] - u_pred[n, :], ord=8) / np.linalg.norm(FE_sol[n, :], ord=8)
        error = np.abs(FE_sol[n, :] - u_pred[n, :])
        i_peak = np.argmax(error)
        boundary_flag[n] = boundary[i_peak]

    return u_pred, error_uFE, l2_error_uFE, l4_error_uFE, l8_error_uFE, max_temp, boundary_flag

def read_error_history(File):
    iterations = []
    L2_errors = []
    Max_errors = []
    Mean_errors = []
    with open(File, 'r') as file:
        for line in file:
            if line.startswith('It:'):
                parts = line.split(',')
                # Extract Iteration number
                iteration = int(parts[0].split(':')[1].strip())
                iterations.append(iteration)

                # Extract L2_Error
                l2_part = parts[2].strip()
                L2_error = float(l2_part.split(':')[1].strip())
                L2_errors.append(L2_error)

                # Extract Max_Error
                max_part = parts[3].strip()
                Max_error = float(max_part.split(':')[1].strip())
                Max_errors.append(Max_error)

                # Extract Mean_Error
                mean_part = parts[4].strip()
                Mean_error = float(mean_part.split(':')[1].strip())
                Mean_errors.append(Mean_error)
    return iterations, L2_errors,  Max_errors, Mean_errors

def read_residual_history(File):
    Weight = []
    Max_Error = []

    with open(File, 'r') as file:
        for line in file:
            if line.startswith('Npt:'):
                parts = line.split(',')
                # Extract Weights
                Weight_part = parts[6].strip()
                Weight_value = float(Weight_part.split(':')[1].strip())
                Weight.append(Weight_value)

                # Extract Max_Error
                max_part = parts[2].strip()
                Max_error = float(max_part.split(':')[1].strip())
                Max_Error.append(Max_error)
    return Weight, Max_Error

def make_error_convergence_plot():
    # Plot Mean L2 Error on the left y-axis (linear scale)
    fixed_y_range_max_errors = (0, np.max(Max_errors) * 1.05)  # Adjust these values as needed
    fixed_y_range_l2_errors = (0, np.max(L2_errors) * 1.05)  # Adjust these values as needed

    fig, ax1 = plt.subplots()
    ax1.plot(iterations, Max_errors, marker='o', linestyle='-', color='b', label='Max Error')
    ax1.plot(iterations, Mean_errors, marker='o', linestyle='-', color='g', label='Mean Error')
    ax1.set_xlabel('Epoch #')
    ax1.set_ylabel('Max FE Error')
    ax1.set_ylim(fixed_y_range_max_errors)
    ax1.legend(loc='upper right', bbox_to_anchor=(1, 1))
    ax2 = ax1.twinx()
    ax2.plot(iterations, L2_errors, marker='o', linestyle='-', color='r', label='Mean L2 Error')
    ax2.set_yscale('log')
    ax2.set_ylabel('Mean L2 Error')
    ax2.set_ylim(fixed_y_range_l2_errors)
    ax2.legend(loc='upper right', bbox_to_anchor=(1, 0.85))
    plt.title('Error History Over ' + str(iterations[-1]) + ' Iterations')
    plt.show()

def make_solition_field_plots():
    X = np.outer(np.linspace(0, 1, int(51)), np.ones(int(51)))
    Y = np.outer(np.linspace(0, 1, int(51)), np.ones(int(51))).T
    FE_sol = solution_data[:, num_dim:num_Dofs + num_dim]
    Input_list = [501] # Add samples numbers for models which you have interest in viewing the solution field.
    for i in range(len(Input_list)):
        solution = np.reshape(u_pred[Input_list[i], :], [51, 51])
        solution_FEA = np.reshape(FE_sol[Input_list[i], :], [51, 51])
        max_error = np.round(np.max(np.abs(solution_FEA - solution)), 1)

        fig = plt.figure(figsize=plt.figaspect(0.333))
        ax = fig.add_subplot(1, 3, 1, projection='3d')
        ax.plot_surface(X, Y, solution, cmap=matplotlib.cm.coolwarm)
        ax.set_xlabel('x [m]')
        ax.set_ylabel('y [m]')
        ax.set_zlabel('Temperature [K]')
        plt.title('Model Solution')

        # Second plot: FEA Solution
        ax = fig.add_subplot(1, 3, 2, projection='3d')
        ax.plot_surface(X, Y, solution_FEA, cmap=matplotlib.cm.coolwarm)
        ax.set_xlabel('x [m]')
        ax.set_ylabel('y [m]')
        ax.set_zlabel('Temperature [K]')
        plt.title('FEA Solution')

        # Third plot: Relative Error
        ax = fig.add_subplot(1, 3, 3, projection='3d')
        ax.plot_surface(X, Y, solution_FEA - solution, cmap=matplotlib.cm.coolwarm)
        ax.set_xlabel('x [m]')
        ax.set_ylabel('y [m]')
        ax.set_zlabel('Temperature [K]')
        plt.title('Relative Error')

        # Top and bottom labels
        if Input_list[i] < num_train:
            label = ('Training Input #' + str(Input_list[i]))
            fig.text(0.5, 0.95, label, ha='center', va='center', fontsize=14)
            #label = 'Maximum Error = ' + str(max_error) + ' (' + str(max_percent) + '%)'
            #fig.text(0.5, 0.05, label, ha='center', va='center', fontsize=14)
        else:
            label = ('Test Sample #' + str(Input_list[i]))
            fig.text(0.5, 0.95, label, ha='center', va='center', fontsize=14)
            #label = ('Training Set\'s Max Temp: ' + str(int(max_trained_temp)) + '     ' +
            #         'Test Sample\'s Max Temp: ' + str(int(np.max(solution_FEA))))
            #fig.text(0.5, 0.05, label, ha='center', va='center', fontsize=14)
        plt.show()

def make_error_histogram_plot():
    fig, ax = plt.subplots()
    hist_data = error_uFE[0:num_train]
    ax.hist(hist_data, bins='auto', color=colors[0], edgecolor='black')
    ax.set_xlabel('Max Error in Peak Temperature')
    ax.set_ylabel('Frequency')

    ax_inset = inset_axes(ax, width="70%", height="70%", loc="upper right", bbox_to_anchor=(0.2, 0.15, 0.8, 0.8),
                          bbox_transform=ax.transAxes)
    # Define the range for zooming into the upper tail
    upper_tail_limit = np.percentile(hist_data, 90)  # Zoom in on the top 10% of the data
    ax_inset.hist(hist_data[hist_data > upper_tail_limit], bins='auto', color=colors[0], edgecolor='black')
    ax_inset.set_xlim(upper_tail_limit, np.max(hist_data) * 1.5)
    ax_inset.set_xlabel('')
    ax_inset.set_title(r'Detail of $P_{90}$')
    fig.suptitle('Error Histogram (Training)')
    plt.show()

    # TESTING DATA
    fig, ax = plt.subplots()
    hist_data = error_uFE[num_train:]
    ax.hist(hist_data, bins='auto', color=colors[0], edgecolor='black')
    ax.set_xlabel('Max Error in Peak Temperature')
    ax.set_ylabel('Frequency')

    # Create inset plot within the histogram subplot
    ax_inset = inset_axes(ax, width="70%", height="70%", loc="upper right", bbox_to_anchor=(0.2, 0.15, 0.8, 0.8),
                          bbox_transform=ax.transAxes)

    # Define the range for zooming into the upper tail
    upper_tail_limit = np.percentile(hist_data, 90)  # Zoom in on the top 10% of the data
    ax_inset.hist(hist_data[hist_data > upper_tail_limit], bins='auto', color=colors[0], edgecolor='black')
    ax_inset.set_xlim(upper_tail_limit, np.max(hist_data) * 1.5)
    ax_inset.set_xlabel('')
    ax_inset.set_title(r'Detail of $P_{90}$')
    fig.suptitle('Error Histogram (Testing)')
    plt.show()

def make_error_scatter_plot():
    normalized_error_uFE = error_uFE / max_temp
    AXIS_LABEL_SIZE = 18
    TICK_LABEL_SIZE = 16
    LEGEND_SIZE = 18
    average_l2 = np.mean(l2_error_uFE[500:])
    max_error = np.max(normalized_error_uFE[500:])
    fig, ax = plt.subplots(figsize=(20, 8))

    ax.scatter(max_temp[500:], l2_error_uFE[500:], marker='o', label='L2 Norm')
    ax.scatter(max_temp[500:], l8_error_uFE[500:], marker='o', label='L8 Norm')
    ax.scatter(max_temp[500:], normalized_error_uFE[500:], marker='o', label='L-Inf Norm')

    # --- START: Modified Code for External Labels ---

    # 1. Add horizontal line for the average L2 norm
    ax.axhline(y=average_l2, color='black', linestyle='--', linewidth=2)

    # 2. Use annotate to place the text outside the plot on the right
    ax.annotate(f'Average L2: \n {average_l2:.3f}',
                xy=(1, average_l2),
                xycoords=('axes fraction', 'data'),
                xytext=(15, 0),
                textcoords='offset points',
                fontsize=TICK_LABEL_SIZE - 4,
                color='black',
                va='center')

    # 3. Add horizontal line for the max error
    ax.axhline(y=max_error, color='black', linestyle='--', linewidth=2)

    # 4. Use annotate for the max error label
    ax.annotate(f'Max Error (L-Inf): \n {max_error:.3f}',
                xy=(1, max_error),
                xycoords=('axes fraction', 'data'),
                xytext=(15, 0),
                textcoords='offset points',
                fontsize=TICK_LABEL_SIZE - 4,
                color='black',
                va='center')

    # --- END: Modified Code ---

    ax.set_xlabel("Maximum Temperature", fontsize=AXIS_LABEL_SIZE)
    ax.set_ylabel("Normalized Error", fontsize=AXIS_LABEL_SIZE)
    ax.tick_params(axis='x', labelsize=TICK_LABEL_SIZE)
    ax.tick_params(axis='y', labelsize=TICK_LABEL_SIZE)
    ax.legend(fontsize=LEGEND_SIZE, loc='upper left', bbox_to_anchor=(0, 0.95))
    plt.tight_layout()
    plt.show()

def make_classified_error_plot():
    # Code for the identification of values
    train_inputs = solution_data[:num_train, 0:num_dim]
    test_inputs = solution_data[500:, 0:num_dim]
    peak_training_temperature = np.max(np.max(u_pred[:num_train,:], axis=1)) - 700
    peak_testing_temperature = np.max(u_pred[500:, :], axis=1) - 700
    norm_temp_diff = peak_testing_temperature / peak_training_temperature * 100

    hull = ConvexHull(train_inputs)
    delaunay = Delaunay(test_inputs[hull.vertices])
    is_inside = delaunay.find_simplex(test_inputs) >= 0

    Distances_file_path = '/Users/nwade/PycharmProjects/StochasticPINN/FE_Data/Solution_data_' + str(
        int(Distribution)) + '/' + Level + '/Hull_distance.txt'
    if os.path.exists(Distances_file_path):
        print(f"Loading distances from '{Distances_file_path}'...")
        distances_array = np.loadtxt(Distances_file_path)
    else:
        print("File not found. Computing distances from scratch...")
        Distances = []
        for n in range(len(test_inputs)):
            point, dist = find_closest_point_on_hull(test_inputs[n], hull)
            Distances.append(dist)
        distances_array = np.array(Distances)
        np.savetxt(Distances_file_path, distances_array, fmt='%.18e')
        print(f"Distances computed and saved to '{Distances_file_path}'")

    # Compute Flags
    flag_outlier_convex_hull = ~is_inside
    flag_outlier_temp = peak_testing_temperature > peak_training_temperature
    print(f"Outlier_temp count: {sum(flag_outlier_temp):.2f}")
    flag_out_of_bounds = flag_outlier_convex_hull

    error_uFE_test = error_uFE[500:]
    flagged_errors = error_uFE_test[flag_outlier_convex_hull]
    non_flagged_errors = error_uFE_test[~flag_outlier_convex_hull]

    # 1. Sum of all values for which the flag is true
    sum_flagged_errors = np.sum(flagged_errors)

    # 2. Average of the errors for which the flag is true
    avg_flagged_errors = np.mean(flagged_errors)

    # 3. Average of the non-flagged values
    avg_non_flagged_errors = np.mean(non_flagged_errors)

    # 4. Compare the averages
    print(f"Sum of errors for flagged values: {sum_flagged_errors:.2f}")
    print(f"Number of flagged values: {len(flagged_errors):.2f}")
    print(f"Average of errors for flagged values: {avg_flagged_errors:.2f}")
    print(f"Average of errors for non-flagged values: {avg_non_flagged_errors:.2f}")

    norm_distance = distances_array/np.max(distances_array)
    scatter = plt.scatter(
        peak_testing_temperature + 700,
        error_uFE[500:] / np.max(solution_data[500:, num_dim:num_dim + 2601], axis=1) * 100,
        c=norm_distance,
        cmap='coolwarm',
        s=40
    )
    cbar = plt.colorbar(scatter)
    cbar.set_label('Percentage Peak of Training Temperature')
    plt.xlabel("Sample's Peak Temperature")
    plt.ylabel('% Max Sample Error')
    plt.show()

    c = np.max(solution_data[:num_train, num_dim:num_dim + 2601], axis=1)/peak_training_temperature
    scatter = plt.scatter(
        np.max(solution_data[:num_train, num_dim:num_dim + 2601], axis=1),
        error_uFE[0:num_train],
        c=c,
        cmap='coolwarm',
        s=40
    )
    cbar = plt.colorbar(scatter)
    cbar.set_label('Percentage Peak of Training Temperature')
    plt.xlabel("Sample's Peak Temperature")
    plt.ylabel('% Max Sample Error')
    plt.show()

    mask = distances_array > .25

    # Prepare the data for the scatter plot by applying the mask to each array
    x_data = (peak_testing_temperature + 700)[mask]
    y_data = (error_uFE[500:])[mask]
    color_data = (distances_array)[mask]

    # Create the scatter plot using only the filtered data
    scatter = plt.scatter(
        x_data,
        y_data,
        c=color_data,
        cmap='coolwarm',
        s=40
    )

    # --- The rest of your code remains the same ---
    cbar = plt.colorbar(scatter)
    cbar.set_label('Percentage Peak of Training Temperature')
    plt.xlabel("Sample's Peak Temperature")
    plt.ylabel('% Max Sample Error')
    plt.show()

    # Custom color/size map
    boundary_flag_test = boundary_flag[500:]
    colors = []
    sizes = []

    for outlier, out_of_bounds, boundary in zip(
            flag_outlier_temp, flag_out_of_bounds, boundary_flag_test):

        # Priority: combined flags first
        if out_of_bounds and outlier:
            colors.append('green')  # New color for out_of_bounds + boundary
            sizes.append(30)
        elif outlier:
            colors.append('blue')
            sizes.append(30)
        elif out_of_bounds:
            colors.append('red')
            sizes.append(30)
        else:
            colors.append('black')
            sizes.append(30)

    # Scatter plot with color-coded flags
    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(
        peak_testing_temperature + 700,
        error_uFE[500:],
        c=colors,
        s=sizes
    )

    legend_elements = [
        mpatches.Patch(color='green', label='Outlier Temperature and Outlier Input'),
        mpatches.Patch(color='blue', label='Outlier Temperature'),
        mpatches.Patch(color='red', label='Outlier Input'),
        mpatches.Patch(color='black', label='No Flag'),
    ]

    plt.legend(handles=legend_elements, fontsize=12, loc='upper left')
    plt.xlabel("Max Temperature [K]", fontsize=14)
    plt.ylabel(r'Maximum Per-Sample Error (MPSE)', fontsize=14)
    plt.title('Testing Errors Outlier Flag')
    #plt.ylim([0,80])
    plt.show()

    colors = []
    sizes = []
    for outlier, out_of_bounds in zip(flag_outlier_temp, flag_out_of_bounds):
        if out_of_bounds:
            colors.append('red')
            sizes.append(30)
        elif outlier:
            colors.append('red')
            sizes.append(30)
        else:
            colors.append('black')
            sizes.append(30)

    # Scatter plot with color-coded flags
    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(
        peak_testing_temperature + 700,
        error_uFE[500:],
        c=colors,
        s=sizes
    )

    # Updated legend with 5 categories
    legend_elements = [
        mpatches.Patch(color='red', label='Outlier Flag'),
        mpatches.Patch(color='black', label='No Flag'),
    ]

    plt.legend(handles=legend_elements, fontsize=12)
    plt.xlabel("Max Temperature [K]", fontsize=14)
    plt.ylabel(r'Maximum Per-Sample Error (MPSE)', fontsize=14)
    plt.title('Testing Errors Outlier Flag')
    plt.show()

    colors = []
    sizes = []
    for outlier, boundary in zip(flag_outlier_temp, boundary_flag_test):
        if boundary:
            colors.append('red')
            sizes.append(30)
        elif outlier:
            colors.append('black')
            sizes.append(30)
        else:
            colors.append('black')
            sizes.append(30)

    # Scatter plot with color-coded flags
    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(
        peak_testing_temperature + 700,
        error_uFE[500:],
        c=colors,
        s=sizes
    )

    # Updated legend with 5 categories
    legend_elements = [
        mpatches.Patch(color='red', label='Boundary Flag'),
        mpatches.Patch(color='black', label='No Flag'),
    ]

    plt.legend(handles=legend_elements, fontsize=12)
    plt.xlabel("Max Temperature [K]", fontsize=14)
    plt.ylabel(r'Maximum Per-Sample Error (MPSE)', fontsize=14)
    plt.ylim([0, 130])
    #plt.title('Testing Errors Boundary Flag')
    plt.show()
    pause = []


if __name__ == '__main__':
    # User Inputs
    Trial_num = 13

    # Define File Paths and load saved data
    Study_name = 'Paper_data'
    p = '/Users/nwade/PycharmProjects/StochasticPINN/'
    File_path = p + Study_name + '/Trial_' + str(Trial_num)
    Error_history = File_path + '/2DHeat_error_history.txt'
    Model_location = File_path + '/Model_history/2DHeat_model.h5'
    read_parameters_from_file(File_path + '/Trial_parameters.txt')
    solution_data = np.loadtxt(p + 'FE_data/Solution_data_' + str(int(Distribution)) + '/' + Level + '/Ndim_4_CP_' + str(int(CP_x)) + '_data.txt',delimiter=',')
    iterations, L2_errors, Max_errors, Mean_errors = read_error_history(Error_history)

    # Define model values and build model
    Network = Network_Structure
    B_w = Boundary_Weight
    Num_bc_points = Boundary_Points
    num_train = Npt
    num_test = 1500
    num_dim = 4
    num_Dofs = 51 ** 2
    coordinate_domain = [[0, 1], [0, 1]]
    num_inputs = solution_data.shape[0]

    Input_dict = {}
    Input_dict['Model_loc'] = Model_location
    Input_dict['Coordinate_domain'] = coordinate_domain
    Input_dict['Boundary_Points'] = Num_bc_points
    Input_dict['B_w'] = B_w
    Model = SC_Heat_2D(Input_dict)

    # Solving for  Solution Fields
    u_pred, error_uFE, l2_error_uFE, l4_error_uFE, l8_error_uFE, max_temp, boundary_flag = generate_model_solutions(solution_data, Model)

    # Plots Section
    colors = ['blue', 'green', 'red', 'purple', 'orange']
    make_error_convergence_plot()
    make_error_histogram_plot()
    make_error_scatter_plot()
    make_solition_field_plots()
    make_classified_error_plot()

    # Error Statistics
    print('Number of Training Samples >2%: ' + str(np.sum(error_uFE[0:num_train] > 0.834*2)))
    print('Number of Testing Samples >2%: ' + str(np.sum(error_uFE[500:2000] > 0.834*2)))
    print('Number of Testing Samples >4%: ' + str(np.sum(error_uFE[500:2000] > 0.834*4)))
    print('Number of Testing Samples >5%: ' + str(np.sum(error_uFE[500:2000] > 0.834*5)))
    print('Number of Testing Samples >6%: ' + str(np.sum(error_uFE[500:2000] > 0.834 * 6)))

    print('TrainingErrors:')
    print('Max :' + str(np.round(np.max(error_uFE[0:num_train]),2)))
    print('Mean :' + str(np.round(np.mean(error_uFE[0:num_train]),2)))
    print('Mean L2:' + str(np.round(np.mean(l2_error_uFE[0:num_train]), 8)))
    print('CV :' + str(np.round(np.std(error_uFE[0:num_train])/np.mean(error_uFE[0:num_train]), 2)))

    print('Testing Errors:')
    print('Max :' + str(np.round(np.max(error_uFE[500:2000]), 2)))
    print('Mean :' + str(np.round(np.mean(error_uFE[500:2000]), 2)))
    print('Mean L2:' + str(np.round(np.mean(l2_error_uFE[500:2000]), 8)))
    print('CV :' + str(np.round(np.std(error_uFE[500:2000]) / np.mean(error_uFE[500:2000]), 2)))

    stop = []


