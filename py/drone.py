import numpy as np
from multiprocessing import Pool


class AntennaElement:

    def __init__ (self, position, orientation, length=0.1, weight = 1.0, wavelength=0.15):
        """Create a single antenna element anchored to the drone body."""
        self.position = position
        self.orientation = orientation
        self.length = length
        self.weight = weight
        self.wavelength = wavelength

        # Convert position and orientation into a 4x4 transformation matrix
        import numpy as np
        self.relative_pos = np.eye(4)
        self.relative_pos[:3, :3] = orientation
        self.relative_pos[:3, 3] = position
        self.absolute_pos = self.relative_pos.copy()


    def update_absolute_pos(self, drone_transform):
        """Update absolute pose using the drone's 4x4 transform."""
        self.absolute_pos = np.dot(drone_transform, self.relative_pos)
    
    def set_weight(self, weight):   
        """Set complex weight applied during beamforming."""
        self.weight = weight

    def get_endpoints(self):
        """Return start and end points of the antenna segment in world coords."""
        start_point = self.absolute_pos[:3, 3]
        direction = self.absolute_pos[:3, 0]  # Assuming the antenna points along the local x-axis
        end_point = start_point + direction * self.length
        return start_point, end_point
    
    def plot_element_2d(self, ax, color='red', lwidth=2):
        """Plot the antenna projection onto the XY plane."""
        start, end = self.get_endpoints()
        ax.plot([start[0], end[0]], [start[1], end[1]], color=color, linewidth=lwidth)

    def get_coupling(self, target_antenna):
        """Approximate coupling coefficient to a target antenna."""
        dist_vect = self.absolute_pos[:3, 3] - target_antenna.absolute_pos[:3, 3]
        distance = np.linalg.norm(dist_vect)
        phase = 2 * np.pi * distance / self.wavelength
        # cos theta is the angle between the antenna orientations. This is close to the real beam
        #cos_theta = np.dot(self.absolute_pos[:3, 0], target_antenna.absolute_pos[:3, 0]) / (np.linalg.norm(self.absolute_pos[:3, 0]) * np.linalg.norm(target_antenna.absolute_pos[:3, 0]))
        #coupling = np.exp(-1j * phase) * cos_theta 

        # Let's do this right. The Friis transmission equation. We first calclate gain factors
        ant_e = self.absolute_pos[:3, 0]
        costheta_e = np.dot(ant_e, dist_vect) / (np.linalg.norm(ant_e) * distance)
        sintheta_e = np.sqrt(1 - costheta_e**2)
        E_e = np.cos(np.pi/2 * costheta_e)/ sintheta_e if sintheta_e != 0 else 0  # Element pattern for half-wave dipole
        ant_r = target_antenna.absolute_pos[:3, 0]
        costheta_r = np.dot(ant_r, -dist_vect) / (np.linalg.norm(ant_r) * distance)
        sintheta_r = np.sqrt(1 - costheta_r**2)
        E_r = np.cos(np.pi/2 * costheta_r)/ sintheta_r if sintheta_r != 0 else 0  # Element pattern for half-wave dipole
        # next we need to calculate polarization mismatch factor 
        pol_e = np.cross(ant_e, dist_vect)
        pol_r = np.cross(ant_r, -dist_vect)
        cos_pol_theta = np.dot(pol_e, pol_r) / (np.linalg.norm(pol_e) * np.linalg.norm(pol_r)) if np.linalg.norm(pol_e) !=0 and np.linalg.norm(pol_r) !=0 else 0
        coupling = (E_e * E_r) * np.exp(-1j * phase) * cos_pol_theta 
        return coupling

    def get_weighted_coupling(self, target_antenna):
        """Return coupling scaled by both element weights."""
        return self.weight * target_antenna.weight * self.get_coupling(target_antenna)


class Drone:

    def __init__ (self, ant_elements, position=np.array([0,0,0]), orientation=np.eye(3)):
        """Build a drone with a set of antenna elements and initial pose."""
        self.position = position
        self.orientation = orientation
        self.antenna_elements = ant_elements
        
        # Convert position and orientation into a 4x4 transformation matrix
        self.transform = np.eye(4)
        self.transform[:3, :3] = orientation
        self.transform[:3, 3] = position
        self.update_antenna_positions()

    def update_antenna_positions(self):
        """Push the current drone transform to all antenna elements."""
        for element in self.antenna_elements:
            element.update_absolute_pos(self.transform)

    def set_position(self, position, rotation):
        """Set drone pose and refresh antenna transforms."""
        self.position = position
        self.orientation = rotation
        self.transform[:3, :3] = rotation
        self.transform[:3, 3] = position
        self.update_antenna_positions()

    def plot_drone_2d(self, ax):
        """Plot all antenna elements projected on XY."""
        for element in self.antenna_elements:
            element.plot_element_2d(ax)        


    def optimize_coupling (self, target_antenna):
        """Beamforming toward a given target antenna."""
        ai = [element.get_coupling(target_antenna) for element in self.antenna_elements]
        weights = np.conj(ai) / np.linalg.norm(ai)
        for i, element in enumerate(self.antenna_elements):
            element.set_weight(weights[i])


    def get_power(self, target_antenna):
        """Return received power at the target from weighted array."""
        total_coupling = sum([element.get_weighted_coupling(target_antenna) for element in self.antenna_elements])
        return np.abs(total_coupling**2)
    
    def _compute_power_row(self, args):
        """Compute power for a single grid row (helper for multiprocessing)."""
        x, y_vals, height = args
        row_powers = []
        target_antenna = AntennaElement(position=np.array([0,0,0]), orientation=np.eye(3))
        for y in y_vals:
            t = np.arctan2(y, x)
            rot = np.array([[np.cos(t + np.pi/2), -np.sin(t + np.pi/2), 0],
                            [np.sin(t + np.pi/2), np.cos(t + np.pi/2), 0],
                            [0, 0, 1]])
            pos = np.array([x, y, height])
            transform = np.eye(4)
            transform[:3, :3] = rot
            transform[:3, 3] = pos
            target_antenna.update_absolute_pos(transform)
            row_powers.append(self.get_power(target_antenna))
        return np.array(row_powers)

    def get_power_grid(self, height, range, grid_size, num_processes=None):
        """Compute power grid using multiprocessing for parallel computation.
        
        Parameters:
        -----------
        height : float
            Height of target antenna
        range : float
            Range in x and y directions
        grid_size : int
            Number of grid points in each dimension
        num_processes : int, optional
            Number of processes to use. If None, uses number of CPU cores.
        """
        x_vals = np.linspace(-range, +range, grid_size)
        y_vals = np.linspace(-range, +range, grid_size)
        
        # Prepare arguments for parallel processing
        args_list = [(x, y_vals, height) for x in x_vals]
        
        # Use multiprocessing pool to compute each row in parallel
        with Pool(num_processes) as pool:
            rows = pool.map(self._compute_power_row, args_list)
        
        power_grid = np.array(rows).T  # Transpose to get correct shape (grid_size, grid_size)
        return x_vals, y_vals, power_grid

class DronePath:

    def __init__ (self, drone, path_points, orientation_points, repeat=False):
        """Drive a drone through a list of poses, optionally looping."""
        self.drone = drone
        self.current_index = 0
        self.repeat = repeat
        self.path_points = path_points
        self.orientation_points = orientation_points

        self.drone.set_position(self.path_points[0], self.orientation_points[0])

    def move_along_path(self):
        """Advance the drone to the next waypoint; return False when done."""
        if self.current_index < len(self.path_points):
            self.current_index += 1            
            self.drone.set_position(self.path_points[self.current_index], self.orientation_points[self.current_index])
            return True
        else:
            if self.repeat:
                self.current_index = 0
                self.drone.set_position(self.path_points[0], self.orientation_points[0])
                return True
            return False

    def plot_path_2d(self, ax):
        """Plot the planned path on an XY plane."""
        path_array = np.array(self.path_points)
        ax.plot(path_array[:,0], path_array[:,1], linestyle='--', color='green')


class DronePathCircle(DronePath):

    def __init__ (self, drone, center, radius, num_points=100):
        """Generate a circular flight path with matching yaw orientation."""
        theta = np.linspace(0, 2*np.pi, num_points)
        path_points = [center + radius * np.array([np.cos(t), np.sin(t), 0]) for t in theta]
        orientation_points = [np.array([[np.cos(t + np.pi/2), -np.sin(t + np.pi/2), 0],
                                         [np.sin(t + np.pi/2), np.cos(t + np.pi/2), 0],
                                         [0, 0, 1]]) for t in theta]
        
        
        super().__init__(drone, path_points, orientation_points)
