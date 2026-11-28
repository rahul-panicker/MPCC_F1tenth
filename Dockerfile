FROM osrf/ros:noetic-desktop-full 
RUN apt-get update && apt-get install -y python3-pip git
WORKDIR /home/ros_ws 
COPY ros_ws/src /home/ros_ws/src 
RUN . /opt/ros/noetic/setup.sh && apt-get update && rosdep update --include-eol-distros && rosdep install --from-paths src --ignore-src -y
RUN . /opt/ros/noetic/setup.sh && catkin_make