FROM ros:jazzy-ros-base

ENV DEBIAN_FRONTEND=noninteractive \
    ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST \
    RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    ros-jazzy-navigation2 \
    ros-jazzy-nav2-bringup \
    ros-jazzy-slam-toolbox \
    ros-jazzy-tf2-ros \
    ros-jazzy-rmw-cyclonedds-cpp \
    python3-aiohttp \
    python3-paho-mqtt \
    python3-numpy \
    python3-pil \
    python3-scipy \
    jq \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY app /app
COPY maps /app/maps
COPY run.sh /run.sh
RUN chmod +x /run.sh /app/*.py

ENTRYPOINT ["/run.sh"]
