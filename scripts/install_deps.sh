#!/usr/bin/env bash
# One-time system setup for Ubuntu 24.04 (native, WSL2, or the Mac VM). Needs sudo.
set -euo pipefail
source "$(dirname "$0")/config.sh"

if [[ ! -d /opt/ros/$ROS_DISTRO ]]; then
  echo ">> Installing ROS 2 $ROS_DISTRO"
  sudo apt update && sudo apt install -y software-properties-common curl
  sudo add-apt-repository -y universe
  V=$(curl -s https://api.github.com/repos/ros-infrastructure/ros-apt-source/releases/latest | grep -F tag_name | awk -F'"' '{print $4}')
  curl -L -o /tmp/ros2-apt-source.deb \
    "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${V}/ros2-apt-source_${V}.$(. /etc/os-release && echo "$VERSION_CODENAME")_all.deb"
  sudo dpkg -i /tmp/ros2-apt-source.deb
  sudo apt update
  sudo apt install -y "ros-$ROS_DISTRO-desktop" ros-dev-tools
fi

echo ">> Installing AMBF + SAINT libraries"
sudo apt install -y git tmux build-essential python3-venv python3-pip python-is-python3 \
  libasound2-dev libgl1-mesa-dev xorg-dev libusb-1.0-0-dev \
  libboost-program-options-dev libopencv-dev nlohmann-json3-dev \
  libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev \
  gstreamer1.0-plugins-bad gstreamer1.0-plugins-ugly \
  libgtkmm-3.0-dev libjsoncpp-dev python3-pyqt5

[[ -f /etc/ros/rosdep/sources.list.d/20-default.list ]] || sudo rosdep init
rosdep update

echo ">> Python venv at $BUILD_DIR/venv"
mkdir -p "$BUILD_DIR"
python3 -m venv --system-site-packages "$BUILD_DIR/venv"
"$BUILD_DIR/venv/bin/pip" install -q -r "$REPO_DIR/requirements.txt"
echo "Done. Next: bash scripts/fetch_repos.sh"
