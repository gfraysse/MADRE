# MADRE course

This repository contains the content of the course from the MADRE Master at Sorbonne University.

Last version is for the course on 2027-01-04.

## Slides
Slides are available at [2027-01-04/20270104_MADRE_RL_for_Network_Management.pdf](2027-01-04/20270104_MADRE_RL_for_Network_Management.pdf)

## Code

First step is to clone the repo, create a Python virtualenv and install the requirements.
This is a Machine Learning project so there are a LOT of packages to install.

```bash
git clone https://github.com/gfraysse/MADRE.git
cd MADRE
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

### Training of Q-Learning and SARSA agents on Minigrid
[![Training of Q-Learning Agent on Minigrid "Empty" environment]()](https://github.com/gfraysse/MADRE/raw/refs/heads/main/video/Empty-episode-20.mp4)

Two options here: a Notebook and a Python script. The python script has an additional feature, it displays the State/Action table using ncurses in the terminal.

Here is the [notebook](2027-01-04/20270104_rldemo_minigrid.ipynb). It can be run on [Google Colab](https://colab.research.google.com). Running it in Jupyter might require adaptations.

For the script [2027-01-04/rl_demo_minigrid/rldemo_minigrid.py](2027-01-04/rl_demo_minigrid/rldemo_minigrid.py), here is an example on how to use it:

```bash
cd 2027-01-04/rl_demo_minigrid/
python rldemo_minigrid.py -r -q  -e 300 -a Q-Learning
```

This will run a training of Q-Learning agent on a 3x3 "Empty" Minigrid environemnt for 300 episodes and show the State/Action Q-values in the terminal as well as show the rendering of the environment in a new window.

```bash
usage: rldemo_minigrid.py [-h] [-s {3,4,6,14}] [-a {Q-Learning,SARSA}] [-r] [-q] [-e EPISODES] [-m] [-v]

options:
  -h, --help            show this help message and exit
  -s, --grid_size {3,4,6,14}
                        Size of sides of the grid
  -a, --algorithm {Q-Learning,SARSA}
                        Algorithm to train
  -r, --render          Turn rendering ON
  -q, --qtable          Set display of Q-Table to ON
  -e, --episodes EPISODES
                        Nb of episodes for training
  -m, --multiple        Run multiple experiences
  -v, --visualize       Vizualize experiments
```

### Training of a DQN agent on Atari games

For this part two versions are available

* [2027-01-04/20270104_MADRE_ML_for_Network_Management_tf2_22.ipynb](2027-01-04/20270104_MADRE_ML_for_Network_Management_tf2_22.ipynb): a notebook that can be run on Google Colab.
* [madre_rl_for_networks.py](madre_rl_for_networks.py): a python script 

All the parameters and hyperparameters are variables in the script, simply run it as is but it's best run on a machine with a GPU:
```bash
python madre_rl_for_networks.py
```

Opening [webpage.html](webpage.html) in a browser will display the video recordings showing the performance of the DQN agent after different stages of training.

Example after 6000 steps on Breakout: [![video/Breakout-episode-6000.mp4]()](https://github.com/gfraysse/MADRE/raw/refs/heads/main/video/Breakout-episode-6000.mp4).
