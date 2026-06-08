"""ROS2 launch — RViz2 + robot_state_publisher + heart publisher.

Default invocation runs everything in one command — no second terminal:

    source /opt/ros/humble/setup.bash
    ros2 launch so101_tutorial_heart/launch/display.launch.py

To opt out of the heart publisher (e.g. you want to run it yourself
from another terminal so you can edit it on the fly):

    ros2 launch so101_tutorial_heart/launch/display.launch.py run_heart:=false
"""

import sys
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _read_urdf(default_urdf: str) -> str:
    """Read URDF and rewrite relative mesh paths to absolute file:// URIs.

    RViz/Ogre treats bare paths like `assets/foo.stl` as URLs with host
    `assets` and fails. We resolve them against the URDF's own folder.
    """
    p = Path(default_urdf).resolve()
    return p.read_text().replace(
        'filename="assets/', f'filename="file://{p.parent}/assets/'
    )


def generate_launch_description():
    pkg_root = Path(__file__).resolve().parent.parent
    default_urdf = str(pkg_root / "urdf" / "so101" / "so101_new_calib.urdf")
    default_rviz = str(pkg_root / "config" / "heart.rviz")

    urdf_arg = DeclareLaunchArgument(
        "urdf", default_value=default_urdf, description="URDF file"
    )
    rviz_arg = DeclareLaunchArgument(
        "rviz_config", default_value=default_rviz, description="RViz config"
    )
    use_jsp_arg = DeclareLaunchArgument(
        "use_jsp", default_value="false",
        description="Run joint_state_publisher? Default false so it does "
                    "not race with step5_ros2_heart_publisher.py.",
    )
    run_heart_arg = DeclareLaunchArgument(
        "run_heart", default_value="true",
        description="Also start step5_ros2_heart_publisher.py inside this "
                    "launch (so a single `ros2 launch` is enough). Set to "
                    "false if you want to run the publisher in a separate "
                    "terminal.",
    )
    heart_loop_arg = DeclareLaunchArgument(
        "heart_loop", default_value="true",
        description="Pass --loop to the heart publisher (keeps drawing forever).",
    )

    robot_description = _read_urdf(default_urdf)

    rsp = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        parameters=[{"robot_description": robot_description,
                     "publish_robot_description": True}],
        output="screen",
    )
    jsp = Node(
        package="joint_state_publisher",
        executable="joint_state_publisher",
        condition=IfCondition(LaunchConfiguration("use_jsp")),
        parameters=[{"robot_description": robot_description}],
        output="screen",
    )
    rviz = Node(
        package="rviz2",
        executable="rviz2",
        arguments=["-d", LaunchConfiguration("rviz_config")],
        output="screen",
    )

    heart_script = str(pkg_root / "tutorial" / "step5_ros2_heart_publisher.py")
    heart_cmd = [sys.executable, "-u", heart_script]
    heart_cmd_loop = heart_cmd + ["--loop"]
    heart_pub = ExecuteProcess(
        cmd=heart_cmd_loop,
        condition=IfCondition(LaunchConfiguration("run_heart")),
        output="screen",
    )

    return LaunchDescription([
        urdf_arg, rviz_arg, use_jsp_arg, run_heart_arg, heart_loop_arg,
        rsp, jsp, rviz, heart_pub,
    ])
