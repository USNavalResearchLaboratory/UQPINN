import numpy as np
import matplotlib
from matplotlib import pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from mpl_toolkits.axes_grid1 import make_axes_locatable
def find_highest_value_and_location(filename, n_dim, num_elements_x, num_elements_y):
    highest_values = []  # To store the highest values in each row
    locations = []  # To store the locations of the highest values

    with open(filename, 'r') as file:
        lines = file.readlines()

    for row_number, line in enumerate(lines, start=1):
        # Split the line into values using a comma as the delimiter
        values = list(map(float, line.strip().split(',')))

        # Find the maximum value and its index in the row
        solution = np.reshape(values[n_dim:n_dim+num_elements_y*num_elements_x], [num_elements_x,num_elements_y])
        max_value = np.max(solution)

        loc = np.unravel_index(np.argmax(solution), shape=solution.shape)

        # Store the highest value and its location
        highest_values.append(max_value)
        locations.append((loc))

    return np.array(highest_values), np.array(locations)


# Example usage:
N_dim = 4
Num_elements_x = 51
Num_elements_y = 51
Dist = 6
Level = 'Extreme'
filename = 'FE_Data/Solution_data_' + str(Dist) + '/' + Level + '/Ndim_' + str(N_dim) +'_CP_12_data.txt'
highest_values, locations = find_highest_value_and_location(filename, N_dim, Num_elements_x, Num_elements_y)
Npt = len(highest_values)
location_dict = {}
for loc, value in zip(locations, highest_values):
    key = tuple(loc)  # Use tuple because lists are not hashable
    if key not in location_dict:
        location_dict[key] = value
    else:
        location_dict[key] = max(location_dict[key], value)

# Convert the dictionary back to arrays
unique_locations = np.array(list(location_dict.keys()))
max_values = np.array(list(location_dict.values()))
midpoint = np.median(highest_values)  # Set the desired midpoint value
norm = matplotlib.colors.TwoSlopeNorm(vmin=np.min(highest_values), vcenter=midpoint, vmax=np.max(highest_values))

# Creating histogram
fig, axs = plt.subplots(1, 1, figsize=(10, 5), tight_layout=True)
plt.xlabel('Temperature (k)')
plt.ylabel('Frequency')
#plt.title('Histogram of the Magnitude of Peak Temperatures')
#plt.title('Histogram of Peak Temperatures\n for ' + str(Npt) + ' Random Inputs', fontsize=16)

# Normalize histogram data
hist_data = highest_values
hist_bins = np.linspace(np.min(highest_values), np.max(highest_values), 36)
hist_values, _ = np.histogram(hist_data, bins=hist_bins)
bin_centers = 0.5 * (hist_bins[:-1] + hist_bins[1:])

# Normalize bin values to match the colormap scale
normed_hist = (hist_bins-np.min(max_values))/(np.max(max_values)-np.min(max_values))

# Plot histogram with colormap
colors = plt.cm.Oranges(normed_hist)
axs.bar(bin_centers, hist_values, width=hist_bins[1] - hist_bins[0], color=colors, edgecolor='black')

# Inset plot within the histogram figure
ax_inset = inset_axes(axs, width="80%", height="80%", loc="upper right", bbox_to_anchor=(.35, .2, 0.6, 0.7), bbox_transform=axs.transAxes)

# Creating the scatter plot in the inset_axes
scatter = ax_inset.scatter(unique_locations[:, 0] / 51, unique_locations[:, 1] / 51, c=max_values, cmap='Oranges', s=8)
ax_inset.set_xlim(0.1, 1)
ax_inset.set_ylim(0.1, 0.9)
# Add axis labels and title to the inset plot
ax_inset.set_xlabel('X Location')
ax_inset.set_ylabel('Y Location')
ax_inset.set_title('Spatial Location of the Peak Temperature')

color_bar_axes = inset_axes(ax_inset, width="20%", height="80%", loc="right", bbox_to_anchor=(0.7, 0.05, 0.15, 0.9), bbox_transform=ax_inset.transAxes)
plt.colorbar(scatter, cax=color_bar_axes, orientation='vertical', label='Magnitude')

# Add text with additional information
textstr = f' Number of Stochastic Inputs: {len(highest_values)} \n Number of Unique Locations:  {len(unique_locations)}'
props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
axs.text(0.6375, 0.1875, textstr, transform=axs.transAxes, fontsize=12,
        verticalalignment='top', bbox=props)

plt.show()


# Creating histogram
#fig, axs = plt.subplots(1, 1, figsize=(8, 7), tight_layout=True)
#plt.xlabel('Temperature (k)')
#plt.ylabel('Frequency')
#plt.title('Peak Temperature for \n ' + str(len(highest_values)) + ' Different Stochastic Inputs')
#axs.hist(highest_values, bins=35)
#plt.show()



#fig, axs = plt.subplots(1, 1, figsize=(10, 7), tight_layout=True)
#plt.title('Unique Spacial Locations of Maximum peak')
#plt.xlim(0, 1)
#plt.ylim(0, 1)
#scatter = axs.scatter(unique_locations[:, 0]/51, unique_locations[:, 1]/51, c=max_values, cmap='Oranges')
#plt.colorbar(scatter, ax=axs, label='Magnitude')
#textstr = f'Number of unique locations: {len(unique_locations)}'
#props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
#axs.text(0.05, 0.95, textstr, transform=axs.transAxes, fontsize=12,
#         verticalalignment='top', bbox=props)
#plt.show()

Distribution_mean = np.mean(highest_values)
Distribution_max = np.max(highest_values)
Distribution_std = np.std(highest_values)
Distribution_median = np.median(highest_values)
Coeff = np.std(highest_values-700) / np.mean(highest_values-700)

print(Distribution_max)
print(Distribution_mean)
print(Distribution_median)
print(Distribution_std)
print(Coeff)
# Print the results
#for row_number, (max_value, location) in enumerate(zip(highest_values, locations), start=1):
#    print(f"Row {row_number}: Highest value is {max_value} at position {location}")
