import numpy as np
def line_closest_point(obs_start, obs_end, robot_pos):
    line_direction = (obs_start - obs_end) / np.linalg.norm(obs_start - obs_end)
    moment = np.cross(obs_start, line_direction)
    line_robot_to_obs_start = (robot_pos - obs_start) / np.linalg.norm(robot_pos - obs_start)
    line_robot_to_line_ortho = np.cross(np.cross(line_direction, line_robot_to_obs_start), line_direction)
    line_robot_to_line_ortho /= np.linalg.norm(line_robot_to_line_ortho)
    dist_ortho = np.linalg.norm(np.cross(robot_pos, line_direction) - moment) * line_robot_to_line_ortho
    pp_root = robot_pos - dist_ortho
    dist_2 = robot_pos - obs_start
    dist_3 = robot_pos - obs_end
    dist_obs = np.array([10000.0, 10000.0, 10000.0])
    if (np.linalg.norm(pp_root - obs_start) < np.linalg.norm(obs_end - obs_start) and np.linalg.norm(pp_root - obs_end) < np.linalg.norm(obs_end - obs_start)):
        dist_obs = dist_ortho
    else:
        dist_obs = dist_2 if np.linalg.norm(dist_2) <= np.linalg.norm(dist_3) else dist_3
    closest_point = robot_pos - dist_obs
    return closest_point


############################################################## Geo Copilot ##########################################
# Sphere
def sphere_field(sphere_pos, sphere_rad, sphere_dist, robot_pos):
  # Placeholder implementation
  return np.zeros(3)

def sphere_boundary(sphere_pos, sphere_rad, sphere_dist, robot_pos):
  dist_obs = sphere_dist_calculate(sphere_pos, sphere_rad, robot_pos)
  if np.linalg.norm(dist_obs) < sphere_dist:
    return dist_obs
  return np.zeros(3)

def sphere_closest_point(sphere_pos, sphere_rad, sphere_dist, robot_pos):
  """
  Compute closest point on sphere surface.
  """
  dist_obs = sphere_dist_calculate(sphere_pos, sphere_rad, robot_pos)
  closest_point = np.zeros(3)
  if np.linalg.norm(dist_obs) < sphere_dist:
    closest_point = robot_pos - dist_obs
  return closest_point

def sphere_dist_calculate(sphere_pos, sphere_rad, robot_pos):
  direction = robot_pos - sphere_pos
  direction_normalized = direction / np.linalg.norm(direction)
  dist_obs = (np.linalg.norm(direction) - sphere_rad) * direction_normalized
  return dist_obs

############################################################## Geo Copilot ##########################################
# Line
def line_boundary(line_start, line_end, line_dist, robot_pos):
  """
  Compute vector from robot to line if within threshold distance.
  """
  dist_obs = line_dist_calculate(line_start, line_end, robot_pos)
  bound_line = np.zeros(3)
  if np.linalg.norm(dist_obs) < line_dist:
    bound_line = dist_obs
  return bound_line

# Line
def line_closest_point(line_start, line_end, line_dist, robot_pos):
  """
  Compute closest point on line surface.
  """
  dist_obs = line_dist_calculate(line_start, line_end, robot_pos)
  closest_point = np.zeros(3)
  if np.linalg.norm(dist_obs) < line_dist:
    closest_point = robot_pos - dist_obs
  return closest_point

def line_dist_calculate(line_start, line_end, robot_pos):
  """
  Compute closest distance vector from robot to a line segment.
  """
  line_start = np.array(line_start)
  line_end = np.array(line_end)
  robot_pos = np.array(robot_pos)

  line_vec = line_start - line_end
  line_direction = line_vec / np.linalg.norm(line_vec)

  moment = np.cross(line_start, line_direction)

  robot_to_start = robot_pos - line_start
  line_robot_to_start_dir = robot_to_start / np.linalg.norm(robot_to_start)

  ortho_dir = np.cross(np.cross(line_direction, line_robot_to_start_dir), line_direction)
  ortho_dir = ortho_dir / np.linalg.norm(ortho_dir)

  dist_ortho = np.linalg.norm(np.cross(robot_pos, line_direction) - moment) * ortho_dir

  pp_root = robot_pos - dist_ortho

  dist_2 = robot_pos - line_start
  dist_3 = robot_pos - line_end

  dist_obs = np.array([9999.0, 9999.0, 9999.0])
  if (
      np.linalg.norm(pp_root - line_start) < np.linalg.norm(line_end - line_start) and
      np.linalg.norm(pp_root - line_end) < np.linalg.norm(line_end - line_start)
  ):
    dist_obs = dist_ortho
  else:
    dist_obs = dist_2 if np.linalg.norm(dist_2) <= np.linalg.norm(dist_3) else dist_3

  return dist_obs

############################################################## Geo Copilot ##########################################
# Plane
def rectangular_plane_boundary(obs1, obs2, obs3, obs4, plane_dist, robot_pos):
  dist_obs = rectangular_plane_dist_calculate(obs1, obs2, obs3, obs4, robot_pos)
  if np.linalg.norm(dist_obs) < plane_dist:
    return dist_obs
  return np.zeros(3)

def rectangular_plane_closest_point(obs1, obs2, obs3, obs4, plane_dist, robot_pos):
  """
  Compute closest point on plane surface.
  """
  dist_obs = rectangular_plane_dist_calculate(obs1, obs2, obs3, obs4, robot_pos)
  closest_point = np.zeros(3)
  if np.linalg.norm(dist_obs) < plane_dist:
    closest_point = robot_pos - dist_obs
  return closest_point

def rectangular_plane_dist_calculate(obs1, obs2, obs3, obs4, robot_pos):
  dist1 = line_dist_calculate(obs1, obs2, robot_pos)
  dist2 = line_dist_calculate(obs2, obs3, robot_pos)
  dist3 = line_dist_calculate(obs3, obs4, robot_pos)
  dist4 = line_dist_calculate(obs4, obs1, robot_pos)

  line1 = obs4 - obs2
  line2 = obs4 - obs3
  plane_n = np.cross(line1, line2)
  plane_n = plane_n / np.linalg.norm(plane_n)

  dist_point1_plane = np.dot(obs1, plane_n)
  dist_robot_plane = np.dot(robot_pos, plane_n) - dist_point1_plane
  dist_ortho = dist_robot_plane * plane_n

  pp_foot = robot_pos - dist_ortho

  def normalized(v):
    return v / np.linalg.norm(v)

  n_obs1 = normalized(obs1 - pp_foot)
  n_obs2 = normalized(obs2 - pp_foot)
  n_obs3 = normalized(obs3 - pp_foot)
  n_obs4 = normalized(obs4 - pp_foot)

  c1 = normalized(np.cross(n_obs1, n_obs2))
  c2 = normalized(np.cross(n_obs2, n_obs3))
  c3 = normalized(np.cross(n_obs3, n_obs4))
  c4 = normalized(np.cross(n_obs4, n_obs1))

  # Compare using np.allclose to avoid float equality
  if np.allclose(c1, c2) and np.allclose(c2, c3) and np.allclose(c3, c4) and np.allclose(c4, c1):
    dist_obs = dist_ortho
  else:
    dists = [dist1, dist2, dist3, dist4]
    norms = [np.linalg.norm(d) for d in dists]
    min_index = np.argmin(norms)
    dist_obs = dists[min_index]

  return dist_obs

def circular_plane_ortho_vector(circle_center, plane_normal, obs_rad, robot_pos):
  d = np.dot(robot_pos, plane_normal) - np.dot(circle_center, plane_normal)
  ortho_plane = d * plane_normal
  return ortho_plane

# Cubic
def cubic_boundary(obs1, obs2, obs3, obs4, obs5, obs6, obs7, obs8, cubic_dist, robot_pos):
  cubis_dist_obs = cubic_dist_calculate(obs1, obs2, obs3, obs4, obs5, obs6, obs7, obs8, cubic_dist,
                                             robot_pos)
  return np.mean(cubis_dist_obs[:3, :], axis=1)


def cubic_closest_point(obs1, obs2, obs3, obs4, obs5, obs6, obs7, obs8, cubic_dist, robot_pos):
  """
  Compute closest point on cubic surface.
  """
  cubis_dist_obs = cubic_dist_calculate(obs1, obs2, obs3, obs4, obs5, obs6, obs7, obs8, cubic_dist,
                                             robot_pos)
  dist_obs = np.mean(cubis_dist_obs[:3, :], axis=1)
  closest_point = np.zeros(3)
  if np.linalg.norm(dist_obs) < cubic_dist:
    closest_point = robot_pos - dist_obs
  return closest_point

def cubic_dist_calculate(obs1, obs2, obs3, obs4, obs5, obs6, obs7, obs8, cubic_dist, robot_pos):
  faces = [
      (obs1, obs2, obs3, obs4),  # front
      (obs5, obs6, obs7, obs8),  # back
      (obs1, obs2, obs6, obs5),  # bottom
      (obs5, obs1, obs4, obs8),  # left
      (obs4, obs3, obs7, obs8),  # top
      (obs2, obs6, obs7, obs3),  # right
  ]

  robot_obs = np.column_stack([
      rectangular_plane_dist_calculate(*face, robot_pos) for face in faces
  ])

  norm_dist_obs = np.linalg.norm(robot_obs, axis=0)
  min_indices = np.where(norm_dist_obs < cubic_dist)[0]

  if len(min_indices) == 0:
    return np.array([np.inf,np.inf,np.inf,np.inf]).reshape(4,1)  # no constraint

  cubis_dist_obs = np.zeros((4, len(min_indices)))
  for i, idx in enumerate(min_indices):
    dist = cubic_each_plane_calculate(*faces[idx], cubic_dist, robot_pos)
    cubis_dist_obs[:, i] = dist

  return cubis_dist_obs

def cubic_each_plane_calculate(obs1, obs2, obs3, obs4, cubic_dist, robot_pos):
  dist1 = line_dist_calculate(obs1, obs2, robot_pos)
  dist2 = line_dist_calculate(obs2, obs3, robot_pos)
  dist3 = line_dist_calculate(obs3, obs4, robot_pos)
  dist4 = line_dist_calculate(obs4, obs1, robot_pos)

  line1 = obs4 - obs2
  line2 = obs4 - obs3
  plane_n = np.cross(line1, line2)
  plane_n /= np.linalg.norm(plane_n)
  dist_point1_plane = np.dot(obs1, plane_n)
  dist_robot_plane = np.dot(robot_pos, plane_n) - dist_point1_plane
  dist_ortho = dist_robot_plane * plane_n
  pp_foot = robot_pos - dist_ortho

  def normalized(v):
    return v / np.linalg.norm(v)

  n1 = normalized(obs1 - pp_foot)
  n2 = normalized(obs2 - pp_foot)
  n3 = normalized(obs3 - pp_foot)
  n4 = normalized(obs4 - pp_foot)

  c1 = normalized(np.cross(n1, n2))
  c2 = normalized(np.cross(n2, n3))
  c3 = normalized(np.cross(n3, n4))
  c4 = normalized(np.cross(n4, n1))

  if np.allclose([c1, c2, c3, c4], c1, rtol=1e-5):
    dist_obs = dist_ortho
  else:
    dists = [dist1, dist2, dist3, dist4]
    norms = [np.linalg.norm(d) for d in dists]
    dist_obs = dists[np.argmin(norms)]

  if np.linalg.norm(dist_obs) < cubic_dist:
    bound_plane = dist_obs
  else:
    bound_plane = np.array([9999.0, 9999.0, 9999.0])

  constraint_with_check = np.append(bound_plane, 1.0)
  return constraint_with_check

############################################################## Geo Copilot ##########################################
# Cylinder
def cylinder_boundary(obs_start, obs_end, obs_rad, cylinder_dist, robot_pos):
  dist_obs = cylinder_dist_calculate(obs_start, obs_end, obs_rad, robot_pos)
  if np.linalg.norm(dist_obs) < cylinder_dist:
    return dist_obs
  else:
    return np.zeros(3)

def cylinder_closest_point(obs_start, obs_end, obs_rad, cylinder_dist, robot_pos):
  """
  Compute closest point on cylinder surface.
  """
  dist_obs = cylinder_dist_calculate(obs_start, obs_end, obs_rad, robot_pos)
  closest_point = np.zeros(3)
  if np.linalg.norm(dist_obs) < cylinder_dist:
    closest_point = robot_pos - dist_obs
  return closest_point

def cylinder_dist_calculate(obs_start, obs_end, obs_rad, robot_pos):
  obs_start = np.array(obs_start)
  obs_end = np.array(obs_end)
  robot_pos = np.array(robot_pos)

  cylinder_axis = (obs_start - obs_end)
  cylinder_axis /= np.linalg.norm(cylinder_axis)

  moment = np.cross(obs_start, cylinder_axis)

  dir_to_obs_start = (robot_pos - obs_start)
  dir_to_obs_start /= np.linalg.norm(dir_to_obs_start)

  ortho_dir = np.cross(np.cross(cylinder_axis, dir_to_obs_start), cylinder_axis)
  ortho_dir /= np.linalg.norm(ortho_dir)

  dist_ortho = (np.linalg.norm(np.cross(robot_pos, cylinder_axis) - moment) - obs_rad) * ortho_dir

  pp_foot = robot_pos - dist_ortho

  start_edge = obs_start + ortho_dir * obs_rad
  dist_to_start = robot_pos - start_edge

  end_edge = obs_end + ortho_dir * obs_rad
  dist_to_end = robot_pos - end_edge

  segment_length = np.linalg.norm(obs_start - obs_end)
  foot_within_segment = (
      np.linalg.norm(pp_foot - start_edge) <= segment_length and
      np.linalg.norm(pp_foot - end_edge) <= segment_length
  )

  if foot_within_segment:
    return dist_ortho

  elif abs(np.dot(cylinder_axis, dir_to_obs_start)) < 0.99:
    # Handle caps of cylinder
    if np.linalg.norm(dist_to_start) < np.linalg.norm(dist_to_end):
      circle_center = obs_start
      plane_normal = cylinder_axis
    else:
      circle_center = obs_end
      plane_normal = -cylinder_axis

    ortho_plane = circular_plane_ortho_vector(circle_center, plane_normal, obs_rad, robot_pos)
    pp_foot_circle = robot_pos - ortho_plane

    if np.linalg.norm(pp_foot_circle - circle_center) < obs_rad:
      return ortho_plane
    else:
      return dist_to_start if np.array_equal(circle_center, obs_start) else dist_to_end

  else:
    # Closest cap only
    return dist_to_start if np.linalg.norm(dist_to_start) <= np.linalg.norm(dist_to_end) else dist_to_end

############################################################## Geo Copilot ##########################################
# Conic
def conic_boundary(obs_start, obs_end, obs_rad, conic_dist, robot_pos):
    dist_obs = conic_dist_calculate(obs_start, obs_end, obs_rad, robot_pos)
    if np.linalg.norm(dist_obs) < conic_dist:
        return dist_obs
    else:
        return np.zeros(3)

def conic_closest_point(obs_start, obs_end, obs_rad, conic_dist, robot_pos):
    """
    Compute closest point on slliipsoid surface.
    """
    dist_obs = conic_dist_calculate(obs_start, obs_end, obs_rad, robot_pos)
    closest_point = np.zeros(3)
    if np.linalg.norm(dist_obs) < conic_dist:
        closest_point = robot_pos - dist_obs
    return closest_point

def conic_dist_calculate(obs_start, obs_end, obs_rad, robot_pos):
    obs_start = np.array(obs_start)
    obs_end = np.array(obs_end)
    robot_pos = np.array(robot_pos)

    length_axis = np.linalg.norm(obs_start - obs_end)
    conic_axis = (obs_start - obs_end) / length_axis
    direct_end_to_robot = (robot_pos - obs_end) / np.linalg.norm(robot_pos - obs_end)

    robot_sign = np.dot(conic_axis, direct_end_to_robot)

    if robot_sign < 0:
        # Bottom circular plane constraint
        ortho_plane = circular_plane_ortho_vector(obs_end, -conic_axis, obs_rad, robot_pos)
        pp_foot = robot_pos - ortho_plane

        if np.linalg.norm(pp_foot - obs_end) <= obs_rad:
            dist_obs = ortho_plane
        else:
            # Edge point constraint
            edge_direction = (pp_foot - obs_end) / np.linalg.norm(pp_foot - obs_end)
            edge_point = edge_direction * obs_rad + obs_end
            dist_obs = robot_pos - edge_point
    else:
        # Side constraint
        pp_triangle = np.cross(direct_end_to_robot, conic_axis)
        pp_triangle = pp_triangle / np.linalg.norm(pp_triangle)
        direct_circle_point = np.cross(conic_axis, pp_triangle)
        direct_circle_point = direct_circle_point / np.linalg.norm(direct_circle_point)

        circle_point = direct_circle_point * obs_rad + obs_end
        dist_obs = line_dist_calculate(obs_start, circle_point, robot_pos)

    return dist_obs

########################################### my constraint class ########################
class cubic_constraint:
  def __init__(self, obs1, obs2, obs3, obs4, obs5, obs6, obs7, obs8, cubic_dist):
    self.obs1 = obs1
    self.obs2 = obs2
    self.obs3 = obs3
    self.obs4 = obs4
    self.obs5 = obs5
    self.obs6 = obs6
    self.obs7 = obs7
    self.obs8 = obs8
    self.cubic_dist = cubic_dist

  def cal_closest_point(self, robot_pos):
    cubis_dist_obs = cubic_dist_calculate(self.obs1, self.obs2, self.obs3, self.obs4, self.obs5, self.obs6, self.obs7,
                                          self.obs8, self.cubic_dist,
                                          robot_pos)
    dist_obs = np.mean(cubis_dist_obs[:3, :], axis=1)
    closest_point = np.zeros(3)
    if np.linalg.norm(dist_obs) < self.cubic_dist:
      closest_point = robot_pos - dist_obs
    return closest_point

  def get_dist(self):
    return self.cubic_dist

  def set_dist(self,lr):
    self.cubic_dist = lr


class sphere_constraint:
  def __init__(self,sphere_pos, sphere_rad, sphere_dist):
    self.sphere_pos = sphere_pos
    self.sphere_rad = sphere_rad
    self.sphere_dist = sphere_dist

  def cal_closest_point(self, robot_pos):
    """
      Compute closest point on sphere surface.
      """
    dist_obs = sphere_dist_calculate(self.sphere_pos, self.sphere_rad, robot_pos)
    closest_point = np.zeros(3)
    if np.linalg.norm(dist_obs) < self.sphere_dist:
      closest_point = robot_pos - dist_obs
    return closest_point

  def get_dist(self):
    return self.sphere_dist

  def set_dist(self, lr):
    self.sphere_dist = lr

class plane_constraint:
  #rectangular_plane_closest_point
  def __init__(self,obs1, obs2, obs3, obs4, plane_dist):
    self.obs1 = obs1
    self.obs2 = obs2
    self.obs3 = obs3
    self.obs4 = obs4
    self.plane_dist = plane_dist

  def cal_closest_point(self, robot_pos):
    """
      Compute closest point on plane surface.
      """
    dist_obs = rectangular_plane_dist_calculate(self.obs1, self.obs2, self.obs3, self.obs4, robot_pos)
    closest_point = np.zeros(3)
    if np.linalg.norm(dist_obs) < self.plane_dist:
      closest_point = robot_pos - dist_obs
    return closest_point

  def get_dist(self):
    return self.plane_dist

  def set_dist(self, lr):
    self.plane_dist = lr

class cylinder_constraint:
  #rectangular_plane_closest_point
  def __init__(self,obs_start, obs_end, obs_rad, cylinder_dist):
    self.obs_start = obs_start
    self.obs_end = obs_end
    self.obs_rad = obs_rad
    self.cylinder_dist = cylinder_dist

  def cal_closest_point(self, robot_pos):
    """
      Compute closest point on plane surface.
      """
    """
      Compute closest point on cylinder surface.
      """
    dist_obs = cylinder_dist_calculate(self.obs_start, self.obs_end, self.obs_rad, robot_pos)
    closest_point = np.zeros(3)
    if np.linalg.norm(dist_obs) < self.cylinder_dist:
      closest_point = robot_pos - dist_obs
    return closest_point

  def get_dist(self):
    return self.cylinder_dist

  def set_dist(self, lr):
    self.cylinder_dist = lr

class cone_constraint:
  #rectangular_plane_closest_point
  def __init__(self,obs_start, obs_end, obs_rad, cone_dist):
    self.obs_start = obs_start
    self.obs_end = obs_end
    self.obs_rad = obs_rad
    self.cone_dist = cone_dist

  def cal_closest_point(self, robot_pos):
    """
      Compute closest point on plane surface.
      """
    """
      Compute closest point on cylinder surface.
      """
    """
        Compute closest point on slliipsoid surface.
        """
    dist_obs = conic_dist_calculate(self.obs_start, self.obs_end, self.obs_rad, robot_pos)
    closest_point = np.zeros(3)
    if np.linalg.norm(dist_obs) < self.cone_dist:
      closest_point = robot_pos - dist_obs
    return closest_point

  def get_dist(self):
    return self.cone_dist

  def set_dist(self, lr):
    self.cone_dist = lr