"""YuHou copies your upper body from the webcam in MuJoCo physics, viewed in RViz2.

The MuJoCo bridge (humanoid_description yuhou_mujoco.launch.py) holds the legs; pose_imitation_node.py streams the arm
and head joints to it as one-point JointTrajectory goals. Offline check of the same chain: software/ai/sim/mujoco/
check_imitation.py.
    ros2 launch humanoid_perception yuhou_imitation_mujoco.launch.py                  # mirror mode, camera 0
    ros2 launch humanoid_perception yuhou_imitation_mujoco.launch.py viewer:=true     # also the MuJoCo viewer
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, FindExecutable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    cfg = {k: LaunchConfiguration(k) for k in ('camera', 'mirror', 'preview', 'rviz', 'viewer')}
    args = [
        DeclareLaunchArgument('camera', default_value='0', description='OpenCV camera index'),
        DeclareLaunchArgument('mirror', default_value='true',
                              description='true: the robot moves like your mirror image (your right arm -> its left)'),
        DeclareLaunchArgument('preview', default_value='true', description='show the camera window with joint angles'),
        DeclareLaunchArgument('rviz', default_value='true', description='open RViz2'),
        DeclareLaunchArgument('viewer', default_value='false', description='open the MuJoCo viewer'),
    ]
    share = FindPackageShare('humanoid_description')
    sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([share, 'launch', 'yuhou_mujoco.launch.py'])),
        launch_arguments={'rviz': cfg['rviz'], 'viewer': cfg['viewer']}.items())
    robot_description = ParameterValue(
        Command([PathJoinSubstitution([FindExecutable(name='xacro')]), ' ',
                 PathJoinSubstitution([share, 'urdf', 'yuhou_cad.urdf'])]),
        value_type=str)
    imitation = Node(package='humanoid_perception', executable='pose_imitation_node.py', output='screen',
                     parameters=[{'robot_description': robot_description, 'output': 'commands',
                                  'camera': ParameterValue(cfg['camera'], value_type=int),
                                  'mirror': ParameterValue(cfg['mirror'], value_type=bool),
                                  'preview': ParameterValue(cfg['preview'], value_type=bool)}])
    return LaunchDescription(args + [sim, imitation])
