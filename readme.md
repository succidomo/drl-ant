## connect to vm
'''
ssh -i ~/.ssh/id_rsa guser@20.36.11.244
or for gpu vm 
ssh -i ~/.ssh/and_gpu.pem anduser@20.57.140.254
'''

### location
'''
~/sandbox/ant
'''

### Start a new screen session named "ant"
'''
screen -S ant
'''

### Activate env and start training
'''
source ant-env/bin/activate
python train_ant.py
'''

## Environment setup for watch_ant.py
'''
#### create ant env
python -m venv ant-env
#### activate ant env
ant-env\Scripts\activate

pip install torch torchvision torchaudio
pip install stable-baselines3[extra] tensorboard tqdm
'''

### TD3 Env Setup
'''
mkdir td3_from_scratch && cd td3_from_scratch
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install torch gymnasium[mujoco] numpy tqdm
'''

### SAC Env Setup
'''
#### Update system
sudo apt update && sudo apt upgrade -y

#### Install Python + venv + git
sudo apt install python3 python3-venv python3-pip git screen -y

#### Create a project directory
mkdir ~/ant_rl && cd ~/ant_rl

#### Create virtual environment
python3 -m venv ant-env
source ant-env/bin/activate

#### Upgrade pip
pip install --upgrade pip

#### Install PyTorch CPU (fast download) + RL stuff
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install "gymnasium[mujoco]" stable-baselines3[extra] tensorboard

#### (Optional but nice) Install tmux as backup to screen
sudo apt install tmux -y
'''

### Run Training script in screen
'''
#### Start a new screen session named "ant"
screen -S ant

#### Activate env and start training
source ant-env/bin/activate
python train_ant.py

#### exit
Ctrl + A    then    D

#### reenter
screen -r ant
'''

### Tensorboard Setup
'''
#### In act-env
tensorboard --logdir ./ant_logs/ --host 0.0.0.0 --port 6006

#### seperate cmd local pc
ssh -i ~/.ssh/id_rsa -f -N -L 6006:localhost:6006 guser@20.36.11.244
ssh -i ~/.ssh/and_gpu.pem -f -N -L 6006:localhost:6006 anduser@20.57.140.254

#### open on PC
http://localhost:6006/
'''

#### GPU setup and Linux package install
1. Provision the VM: In Azure Portal, create an NC8as T4 v3 (8 vCPUs, 1x T4 GPU). Use Ubuntu 22.04 LTS image. Ensure internet access (default).
2. Diable vm secure boot in settings shard > configuration shard
3. Downgrade kernel to 6.8 (required for driver compatitbility)
'''
sudo apt update
sudo apt install linux-image-6.8.0-1015-azure linux-headers-6.8.0-1015-azure linux-modules-6.8.0-1015-azure  # Install 6.8 components
dpkg --list | egrep -i --color 'linux-image|linux-headers|linux-modules' | awk '{ print $2 }'  # List all installed kernels
sudo apt purge linux-headers-6.14.0-1013-azure linux-image-6.14.0-1013-azure linux-modules-6.14.0-1013-azure  # Remove 6.14 components (adjust if version varies)
sudo apt autoremove  # Clean up
sudo update-grub && sudo update-grub2  # Update bootloader
sudo nano /etc/default/grub # set GRUB_DEFAULT="Advanced options for Ubuntu>Ubuntu, with Linux 6.8.0-1015-azure"
sudo update-grub && sudo reboot
'''

4. Manual NVIDIA GRID Driver Install (Latest for Azure as of Dec 2025)
'''
sudo apt update && sudo apt upgrade -y
sudo apt install build-essential linux-azure -y  # For headers/compilation
echo -e "blacklist nouveau\nblacklist lbm-nouveau" | sudo tee /etc/modprobe.d/nouveau.conf  # Blacklist Nouveau
sudo update-initramfs -u
sudo reboot
'''

5. Download and Install Driver:
'''
wget https://download.microsoft.com/download/0541e1a5-dff2-4b8c-a79c-96a7664b1d49/NVIDIA-Linux-x86_64-570.195.03-grid-azure.run
chmod +x NVIDIA-Linux-x86_64-570.195.03-grid-azure.run
sudo systemctl stop gdm  # Or lightdm/sddm if using other DM (headless OK, no X running)
sudo ./NVIDIA-Linux-x86_64-570.195.03-grid-azure.run  # Accept EULA, install DKMS: Yes, run nvidia-xconfig: Yes (if prompted)
'''
select Yes at "Would you like to register the kernel module sources with DKMS?"

6. Configure GRID: 
'''
sudo cp /etc/nvidia/gridd.conf.template /etc/nvidia/gridd.conf
sudo nano /etc/nvidia/gridd.conf  # Edit: Add IgnoreSP=FALSE and EnableUI=FALSE; remove FeatureType=0 if present
sudo reboot
'''

7. Verify: 
'''
nvidia-smi  # Should show T4 GPU, driver ~570.x, CUDA 12.x
lspci | grep -i NVIDIA  # Confirms detection
'''

3. Package Installs
'''
sudo apt-get update
sudo apt-get install -y python3-venv git build-essential libgl1
python3 -m venv venv
source venv/bin/activate
pip install -U pip
pip install torch --index-url https://download.pytorch.org/whl/cu121  # CUDA 12.1 – perfect for T4
sudo apt install -y screen
pip install gymnasium[mujoco] stable-baselines3 tensorboard numpy
'''