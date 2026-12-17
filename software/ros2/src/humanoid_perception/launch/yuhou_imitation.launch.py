"""YuHou copies your upper body from the webcam, in RViz2 (no physics).

yuhou_playback.py holds the standing pose for the legs (and the odom -> base_link TF) on /stand/joint_states;
pose_imitation_node.py overrides the arm and head joints from MediaPipe Pose and publishes /joint_states.
    ros2 launch humanoid_perception yuhou_imitation.launch.py                 # mirror mode, camera 0
    ros2 launch humanoid_perception yuhou_imitation.launch.py mirror:=false camera:=1 preview:=false
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import Command, FindExecutable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    cfg = {k: LaunchConfiguration(k) for k in ('camera', 'mirror', 'preview', 'rviz')}
    args = [
        DeclareLaunchArgument('camera', default_value='0', description='OpenCV camera index'),
        DeclareLaunchArgument('mirror', default_value='true',
                              description='true: the robot moves like your mirror image (your right arm -> its left)'),
        DeclareLaunchArgument('preview', default_value='true', description='show the camera window with joint angles'),
        DeclareLaunchArgument('rviz', default_value='true', description='open RViz2 with rviz/yuhou.rviz'),
    ]

    share = FindPackageShare('humanoid_description')
    robot_description = ParameterValue(
        Command([PathJoinSubstitution([FindExecutable(name='xacro')]), ' ',
                 PathJoinSubstitution([share, 'urdf', 'yuhou_cad.urdf'])]),
        value_type=str)

    rsp = Node(package='robot_state_publisher', executable='robot_state_publisher', output='screen',
               parameters=[{'robot_description': robot_description}])

    stand = Node(package='humanoid_control', executable='yuhou_playback.py', output='screen',
                 parameters=[{'robot_description': robot_description, 'motion': 'stand'}],
                 remappings=[('/joint_states', '/stand/joint_states')])

    imitation = Node(package='humanoid_perception', executable='pose_imitation_node.py', output='screen',
                     parameters=[{'robot_description': robot_description,
                                  'camera': ParameterValue(cfg['camera'], value_type=int),
                                  'mirror': ParameterValue(cfg['mirror'], value_type=bool),
                                  'preview': ParameterValue(cfg['preview'], value_type=bool),
                                  'base_topic': '/stand/joint_states'}])

    rviz2 = Node(package='rviz2', executable='rviz2', output='log', condition=IfCondition(cfg['rviz']),
                 arguments=['-d', PathJoinSubstitution([share, 'rviz', 'yuhou.rviz'])])

    return LaunchDescription(args + [rsp, stand, imitation, rviz2])
