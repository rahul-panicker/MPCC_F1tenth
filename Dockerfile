FROM osrf/ros:noetic-desktop-full 

# Basic tools 
RUN apt-get update && apt-get install -y python3-pip git

# Acados Installation
ARG ACADOS_VERSION=v0.3.0 
WORKDIR /opt
RUN git clone --depth 1 --branch ${ACADOS_VERSION} \
    --recurse-submodules --shallow-submodules \
    https://github.com/acados/acados.git 

RUN cd acados && \
    mkdir -p build && \
    cd build && \
    cmake .. && \
    make install -j4
ENV ACADOS_SOURCE_DIR=/opt/acados 
ENV LD_LIBRARY_PATH=/opt/acados/lib

# PyPI package installation
COPY requirements.txt /tmp/requirements.txt
RUN pip3 install -r /tmp/requirements.txt
RUN pip3 install --no-deps /opt/acados/interfaces/acados_template

RUN mkdir -p /opt/acados/bin && \
    curl -Lf -o /opt/acados/bin/t_renderer https://github.com/acados/tera_renderer/releases/download/v0.0.34/t_renderer-v0.0.34-linux && \
    chmod +x /opt/acados/bin/t_renderer

# ROS Installation
WORKDIR /home/ros_ws 
COPY ros_ws/src /home/ros_ws/src 
RUN . /opt/ros/noetic/setup.sh && \
    apt-get update && \
    rosdep update --include-eol-distros && \
    rosdep install --from-paths src --ignore-src -y
RUN . /opt/ros/noetic/setup.sh && \
    catkin_make