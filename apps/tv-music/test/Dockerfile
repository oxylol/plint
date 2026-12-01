# A virtual screen with software OpenGL, to run the desktop build of the TV app (test/run.sh).
FROM ubuntu:24.04
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      xvfb xauth libgl1 libegl1 libgl1-mesa-dri libxkbcommon-x11-0 libxkbcommon0 libx11-xcb1 \
      libxcursor1 libxrandr2 libxi6 libx11-6 && rm -rf /var/lib/apt/lists/*
