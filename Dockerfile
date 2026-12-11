FROM osrf/ros:noetic-desktop-full 

# Different fetch location in case Ubuntu servers are down or unreachable
ARG UBUNTU_MIRROR=

RUN if [ -n "$UBUNTU_MIRROR" ]; then sed -i -e "s|archive.ubuntu.com|$UBUNTU_MIRROR|g" -e "s|security.ubuntu.com|$UBUNTU_MIRROR|g" /etc/apt/sources.list; fi

# Basic tools 
RUN apt-get update && apt-get install -y python3-pip git && rm -rf /var/lib/apt/lists/*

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
    make install -j4 && \
    rm -rf /opt/acados/build
ENV ACADOS_SOURCE_DIR=/opt/acados 
ENV LD_LIBRARY_PATH=/opt/acados/lib

# PyPI package installation
COPY requirements.txt /tmp/requirements.txt
RUN pip3 install --no-cache-dir -r /tmp/requirements.txt
RUN pip3 install --no-cache-dir --no-deps /opt/acados/interfaces/acados_template

RUN mkdir -p /opt/acados/bin && \
    curl -Lf -o /opt/acados/bin/t_renderer https://github.com/acados/tera_renderer/releases/download/v0.0.34/t_renderer-v0.0.34-linux && \
    chmod +x /opt/acados/bin/t_renderer

# ROS Installation
WORKDIR /home/ros_ws 
COPY ros_ws/src/f1tenth_mpc/package.xml /home/ros_ws/src/f1tenth_mpc/package.xml 
RUN . /opt/ros/noetic/setup.sh && \
    apt-get update && \
    rosdep update --include-eol-distros && \
    rosdep install --from-paths src --ignore-src -y && \
    rm -rf /var/lib/apt/lists/*
COPY ros_ws/src /home/ros_ws/src 
RUN . /opt/ros/noetic/setup.sh && \
    catkin_make

COPY docker/ros_entrypoint.sh /ros_entrypoint.sh
RUN chmod +x /ros_entrypoint.sh 
ENTRYPOINT [ "/ros_entrypoint.sh" ]
CMD [ "roslaunch","f1tenth_mpc","simulator_amcl.launch" ] 