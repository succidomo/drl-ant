## connect to vm
'''
ssh -i ~/.ssh/id_rsa guser@20.36.11.244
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

#### open on PC
http://localhost:6006/
'''