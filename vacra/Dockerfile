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
    tzdata \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY app /app
COPY maps /app/maps
COPY config.yaml /config.yaml
COPY run.sh /run.sh
RUN chmod +x /run.sh /app/*.py

EXPOSE 8099
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python3 -c "import os, urllib.request; p = os.environ.get('NEATO_WEB_PORT', '8099').strip() or '8099'; urllib.request.urlopen(f'http://127.0.0.1:{p}/api/state', timeout=3)" || exit 1

ENTRYPOINT ["/run.sh"]
