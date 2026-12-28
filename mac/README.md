# Mac (Apple silicon) setup

Don't build ROS 2 on macOS itself. Run Ubuntu 24.04 ARM in VMware Fusion (Juan tested this).

## 1. Create the VM (once)
1. Install **VMware Fusion Pro** (free for personal use; Broadcom account needed).
2. Download **Ubuntu 24.04 Desktop, arm64** ISO from ubuntu.com/download/desktop (ARM section).
3. Fusion > New > drag in the ISO. Then in the VM's Settings:
   - Processors & Memory: 8+ cores, 16 GB+
   - Hard Disk: 80 GB
   - Display: **Accelerate 3D Graphics ON** (AMBF needs OpenGL)
4. Install Ubuntu, then in its terminal:
   ```bash
   sudo apt update && sudo apt install -y open-vm-tools-desktop git && sudo reboot
   ```

## 2. Share the lab folder with the VM
1. Fusion > VM Settings > Sharing > enable, add `~/Desktop/smarts lab`.
2. Rename the share to **`smarts_lab`** (no space, spaces break the build).
3. In the VM:
   ```bash
   bash "/mnt/hgfs/smarts_lab/SAINTSight-TwinCorrection/mac/mount_shared_folder.sh"
   ```
   If `/mnt/hgfs` is empty at first, run this once:
   `sudo vmhgfs-fuse .host:/ /mnt/hgfs -o allow_other`

## 3. Continue with the main README
```bash
cd /mnt/hgfs/smarts_lab/SAINTSight-TwinCorrection
```
Then run "Setup" steps 2 to 5 from the main README. Code stays on the Mac (edit it in
VS Code on the Mac); the build goes to `~/saint_build` inside the VM.
