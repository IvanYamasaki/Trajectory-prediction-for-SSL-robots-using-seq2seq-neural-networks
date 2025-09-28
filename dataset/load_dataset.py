import bisect
import pickle
import numpy as np
import itertools
from sklearn.utils import shuffle


def load_data(file_path):
    """
    Loads and parses a pickled data file containing robot and ball trajectory data.
    """
    with open(file_path, 'rb') as f:
        data = pickle.load(f)
    blue_team = data['blue']
    yellow_team = data['yellow']
    ball = data['ball']

    return blue_team, yellow_team, ball


def merge_teams(team_1, team_2):
    """
    Merges the data from two separate teams into a single data structure.
    """
    data = dict()
    data['position'] = {}
    data['speed'] = {}

    data['position']['x'] = team_1['position']['x'] + team_2['position']['x']
    data['position']['y'] = team_1['position']['y'] + team_2['position']['y']
    data['speed']['x'] = team_1['speed']['x'] + team_2['speed']['x']
    data['speed']['y'] = team_1['speed']['y'] + team_2['speed']['y']
    data['psi'] = team_1['psi'] + team_2['psi']
    data['stop_id'] = team_1['stop_id'] + team_2['stop_id']
    data['time_c'] = team_1['time_c'] + team_2['time_c']

    return data


def get_avg_std_for_robots_merged(data):
    """
    Calculates the mean and standard deviation for all robot features across all trajectories.
    """
    flat_x_coord = np.array(list(itertools.chain(*data['position']['x'])))
    flat_y_coord = np.array(list(itertools.chain(*data['position']['y'])))
    flat_vx = np.array(list(itertools.chain(*data['speed']['x'])))
    flat_vy = np.array(list(itertools.chain(*data['speed']['y'])))
    flat_psi = np.array(list(itertools.chain(*data['psi'])))

    x_coord_avg, x_coord_std = np.mean(flat_x_coord), np.std(flat_x_coord)
    vx_avg, vx_std = np.mean(flat_vx), np.std(flat_vx)
    y_coord_avg, y_coord_std = np.mean(flat_y_coord), np.std(flat_y_coord)
    vy_avg, vy_std = np.mean(flat_vy), np.std(flat_vy)
    psi_avg, psi_std = np.mean(flat_psi), np.std(flat_psi)

    avg = np.asarray((x_coord_avg, y_coord_avg, vx_avg, vy_avg, psi_avg))
    std = np.asarray((x_coord_std, y_coord_std, vx_std, vy_std, psi_std))

    return avg, std


def get_avg_std_for_robots(robots_data):
    """
    Helper function to merge multiple robot datasets and calculate overall stats.
    """
    merged_data = None
    for item in robots_data:
        if merged_data is None:
            merged_data = item
        else:
            merged_data = merge_teams(merged_data, item)

    return get_avg_std_for_robots_merged(merged_data)


def get_avg_std_for_ball(ball_data):
    """
    Calculates the mean and standard deviation for all ball features across all trajectories.
    """
    ball_x, ball_y, ball_vx, ball_vy = [], [], [], []

    for ball_data_set in ball_data:
        for _, value in ball_data_set.items():
            ball_x.append(value['x'])
            ball_y.append(value['y'])
            ball_vx.append(value['v_x'])
            ball_vy.append(value['v_y'])

    ball_x = np.concatenate(ball_x, axis=0)
    ball_y = np.concatenate(ball_y, axis=0)
    ball_vx = np.concatenate(ball_vx, axis=0)
    ball_vy = np.concatenate(ball_vy, axis=0)

    x_ball_avg, x_ball_std = np.mean(ball_x), np.std(ball_x)
    y_ball_avg, y_ball_std = np.mean(ball_y), np.std(ball_y)
    vx_ball_avg, vx_ball_std = np.mean(ball_vx), np.std(ball_vx)
    vy_ball_avg, vy_ball_std = np.mean(ball_vy), np.std(ball_vy)

    ball_avg = np.asarray((x_ball_avg, y_ball_avg, vx_ball_avg, vy_ball_avg))
    ball_std = np.asarray((x_ball_std, y_ball_std, vx_ball_std, vy_ball_std))

    return ball_avg, ball_std


class LoadDataSet:
    """
    Main class for loading, processing, and batching the dataset for the neural network.
    """
    ball_avg = None
    ball_std = None
    robots_avg = None
    robots_std = None

    def __init__(self, look_back, look_forth):
        self.look_back = look_back
        self.look_forth = look_forth

    def get_ball_data(self, ball, stop_id, time_c):
        local = ball.get(stop_id)
        if not local: return None, None
        
        end = bisect.bisect_left(local['time_c'], time_c, 0, len(local['time_c']))
        start = max(end - self.look_back, 0)
        size = end - start
        
        if size == 0: return None, None

        pos_x, pos_y, speed_x, speed_y = local['x'][start:end], local['y'][start:end], local['v_x'][start:end], local['v_y'][start:end]
        mask = [True] * self.look_back
        if size < self.look_back:
            diff = self.look_back - size
            pos_x = np.concatenate([np.array([pos_x[0]] * diff), pos_x])
            pos_y = np.concatenate([np.array([pos_y[0]] * diff), pos_y])
            speed_x = np.concatenate([np.array([speed_x[0]] * diff), speed_x])
            speed_y = np.concatenate([np.array([speed_y[0]] * diff), speed_y])
            mask[0:diff] = [False] * diff
        return np.stack([pos_x, pos_y, speed_x, speed_y]).T, np.array(mask, dtype=bool)

    @staticmethod
    def get_robot_data(data, index):
        x = data['position']['x'][index]
        y = data['position']['y'][index]
        v_x = data['speed']['x'][index]
        v_y = data['speed']['y'][index]
        psi = data['psi'][index]
        time_c = data['time_c'][index]
        return np.stack([x, y, v_x, v_y, psi]).T, time_c

    def load_data(self, data_sets: list, for_test=False):
        robot_data, ball_data = [], []
        for elem in data_sets:
            blue, yellow, ball = load_data(elem + '.pkl')
            new_data = merge_teams(blue, yellow)
            robot_data.append(new_data)
            ball_data.append(ball)
            
        if self.ball_avg is None:
            self.ball_avg, self.ball_std = get_avg_std_for_ball(ball_data)
            self.robots_avg, self.robots_std = get_avg_std_for_robots(robot_data)
            
        data_x, ball_x, ball_mask, data_y = [], [], [], []
        for i in range(len(robot_data)):
            cur_x, cur_ball_x, cur_ball_mask, cur_y = self.create_dataset(robot_data[i], ball_data[i], for_test)
            data_x.append(cur_x)
            ball_x.append(cur_ball_x)
            ball_mask.append(cur_ball_mask)
            data_y.append(cur_y)
        
        data_x = np.concatenate(data_x, axis=0)
        ball_x = np.concatenate(ball_x, axis=0)
        ball_mask = np.concatenate(ball_mask, axis=0)
        data_y = np.concatenate(data_y, axis=0)

        if for_test:
            return data_x, ball_x, ball_mask, data_y
        else:
            return shuffle(data_x, ball_x, ball_mask, data_y, random_state=0)

    def create_dataset(self, robot_data, ball_data, for_test=False):
        '''
        REWRITTEN FUNCTION FOR MODEL B (Boolean Feature)
        
        The main difference in this function is that it now acts as an "organizer".
        Instead of processing each robot individually, it first groups all robot
        trajectories that played together in the same game segment (stop_id).
        It then passes each complete group to the process_points function, giving it
        the context of the entire team.
        '''
        data_x, data_y, ball_x, ball_mask = [], [], [], []
        y_dim = 0 if for_test else 2

        trajectories_by_stop_id = {}
        for i in range(len(robot_data['stop_id'])):
            stop_id = robot_data['stop_id'][i]
            if stop_id not in trajectories_by_stop_id:
                trajectories_by_stop_id[stop_id] = []
            
            robot_trajectory, time_c = self.get_robot_data(robot_data, i)
            
            trajectories_by_stop_id[stop_id].append({
                'trajectory': robot_trajectory, 
                'time_c': time_c
            })

        for stop_id, team_trajectories_data in trajectories_by_stop_id.items():
            if not team_trajectories_data:
                continue

            for target_idx in range(len(team_trajectories_data)):
                self.process_points(target_idx, team_trajectories_data, data_x, data_y, ball_x, ball_data, stop_id, ball_mask, y_dim)

        return np.array(data_x), np.array(ball_x), np.array(ball_mask, dtype=bool), np.array(data_y)

    def process_points(self, target_idx, all_team_data, data_x, data_y, ball_x, ball_data, stop_id, mask, y_dim):
        '''
        MODIFIED FUNCTION FOR MODEL B (Boolean Feature)

        The main difference is that this function now receives the full team context
        ('all_team_data'). For each target robot (target_idx), it calculates its
        distance to the ball and then iterates through the list of all its teammates
        to check if the target robot is indeed the closest one, generating the boolean feature.
        '''
        target_trajectory = all_team_data[target_idx]['trajectory']
        target_time_c = all_team_data[target_idx]['time_c']

        for i in range(len(target_trajectory) - self.look_back - self.look_forth):
            time_idx = min(i + self.look_back, len(target_time_c) - 1)
            time_id = target_time_c[time_idx]
            
            ball_sorted_data, ball_mask_data = self.get_ball_data(ball_data, stop_id, time_id)
            if ball_sorted_data is None:
                continue

            ball_sorted_data_norm = (ball_sorted_data - self.ball_avg) / self.ball_std
            
            x_set = (target_trajectory[i:(i + self.look_back), 0:5] - self.robots_avg[0:5]) / self.robots_std[0:5]
            y_set = (target_trajectory[(i + self.look_back - 1):(i + self.look_back + self.look_forth - 1), y_dim:4] - self.robots_avg[y_dim:4]) / self.robots_std[y_dim:4]

            robot_past_unnormalized = target_trajectory[i:(i + self.look_back)]
            ball_past_unnormalized = ball_sorted_data * self.ball_std + self.ball_avg

            dist_x = robot_past_unnormalized[:, 0] - ball_past_unnormalized[:, 0]
            dist_y = robot_past_unnormalized[:, 2] - ball_past_unnormalized[:, 1]
            target_distance_to_ball = np.sqrt(dist_x**2 + dist_y**2)

            is_closest_robot = np.ones(self.look_back)

            for t in range(self.look_back):
                min_distance_at_t = target_distance_to_ball[t]
                
                for other_idx, other_data in enumerate(all_team_data):
                    if target_idx == other_idx:
                        continue
                    
                    other_trajectory = other_data['trajectory']
                    if i + t < len(other_trajectory):
                        other_robot_pos = other_trajectory[i + t]
                        ball_pos = ball_past_unnormalized[t]

                        other_dist_x = other_robot_pos[0] - ball_pos[0]
                        other_dist_y = other_robot_pos[2] - ball_pos[1]
                        other_dist = np.sqrt(other_dist_x**2 + other_dist_y**2)
                        
                        if other_dist < min_distance_at_t:
                            is_closest_robot[t] = 0.0
                            break
            
            target_distance_to_ball = np.expand_dims(target_distance_to_ball, axis=1)
            is_closest_robot = np.expand_dims(is_closest_robot, axis=1)
            
            distance_norm = (target_distance_to_ball - np.mean(target_distance_to_ball)) / (np.std(target_distance_to_ball) + 1e-6)

            expanded_x_set = np.concatenate([x_set, distance_norm, is_closest_robot], axis=1)
            
            data_x.append(expanded_x_set)
            data_y.append(y_set)
            ball_x.append(ball_sorted_data_norm)
            mask.append(ball_mask_data)

    def convert_to_real(self, robot_data):
        for i in range(np.shape(robot_data)[0]):
            robot_data[i] = robot_data[i] * self.robots_std[0:4] + self.robots_avg[0:4]

    def convert_batch(self, x, y):
        last_pos = x[:, self.look_back - 1, 0:2]
        last_pos = last_pos * self.robots_std[0:2] + self.robots_avg[0:2]
        y_local = y * self.robots_std[2:4] + self.robots_avg[2:4]
        y_local[:, 0] = y_local[:, 0] + last_pos

        for i in range(1, self.look_forth):
            y_local[:, i] = y_local[:, i - 1] + y_local[:, i]

        return y_local