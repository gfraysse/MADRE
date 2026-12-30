# -*- coding: utf-8 -*-
"""derived from Notebook MADRE_RL_for_Networks.ipynb

Originally for MADRE - 12/01/2026

Update for MADRE - 04/01/2027

DQN agent for the training of Atari games

Code mostly taken from Keras documentation at https://keras.io/examples/rl/deep_q_network_breakout/
"""

import gymnasium

from gymnasium import logger as gymlogger
from gymnasium.wrappers import AtariPreprocessing, FrameStackObservation #Monitor

import ale_py

import tensorflow as tf
import numpy as np
import keras
from keras import layers

# to store videos
from gymnasium.wrappers import RecordVideo
import glob
import io
import base64

# to store metrics in a CSV file
import time
import csv
import pickle

"""#### Check that there is a GPU avaiable"""

gpu_list = tf.config.experimental.list_physical_devices('GPU')
print('Number of GPUS available is {}'.format(len(gpu_list)))

"""## Helper functions to visualize the performance of the agent"""
def wrap_env(env):
  env = Monitor(env, './video', force=True)
  return env


def load_model(model_path):
  print(f"Resuming from model {model_path}")
  # main_nn = create_q_model()
  main_nn = keras.saving.load_model(model_path, safe_mode = False)
  target_nn = create_q_model()
  target_nn.set_weights(main_nn.get_weights())

"""# Start Environment and Build Dueling DQN Agent"""
gymnasium.register_envs(ale_py)

# Selection of the environment
#Full list of Atari games environment at https://ale.farama.org/environments/
environment_name = "SpaceInvaders" # @param ["Pong", "Breakout", "MontezumaRevenge","MsPacman","SpaceInvaders"]
save_model = True #True # @param {type:"boolean"}

# Hyperparameters.
resume_from_model = "" # leave empty to build a new model from sratch "Breakout.keras"
load_buffer = False
resume_from_buffer = ""
first_episode = 0
cur_frame = 0


# resume_from_model = "Breakout_1797931363.4188864-episode-6000.keras" # leave empty to build a new model from sratch "Breakout.keras"
# load_buffer = True
# resume_from_buffer = "Breakout_1797931363_buffer.pickle"
# first_episode = 6000
# cur_frame = 185908


num_episodes = 25000 # @param {type:"integer"}
epsilon = 1.0 # @param {type:"number"}
epsilon_decay_rate = 1.1e-6 # @param {type:"number"}
batch_size = 32 # @param {type:"integer"}
replay_buffer_size = 10000 # @param {type:"integer"}
discount = 0.99 # @param {type:"number"}
# How often to update the target network
update_target_network = 500 # @param {type:"integer"}
# Train the model after 4 actions
update_after_actions = 4 # @param {type:"integer"}

seed = 42

def make_env(environment_name, render='rgb_array'):
  # Load gym environment and get action and state spaces
  #env = gymnasium.make("ALE/"+environment_name+"-v5", render_mode="rgb_array")
  env = gymnasium.make(environment_name+"NoFrameskip-v4", render_mode=render)

  env = AtariPreprocessing(env)
  # Stack four frames
  env = FrameStackObservation(env, 4)

  # Record a video every num_episodes steps
  trigger = lambda t: t % 100 == 0
  env = RecordVideo(env, video_folder="./video", episode_trigger=trigger, name_prefix=environment_name, disable_logger=True)
  return env

env = make_env(environment_name)
num_state_feats = env.observation_space.shape
num_actions = env.action_space.n
max_observation_values = env.observation_space.high
print('Number of state features: {}'.format(num_state_feats))
print('Number of possible actions: {}'.format(num_actions))

"""# DQN model"""
def create_q_model():
    # Network defined by the Deepmind paper
    return keras.Sequential(
        [
            layers.Lambda(
                lambda tensor: keras.ops.transpose(tensor, [0, 2, 3, 1]),
                output_shape=(84, 84, 4),
                input_shape=(4, 84, 84),
            ),
            # Convolutions on the frames on the screen
            layers.Conv2D(32, 8, strides=4, activation="relu", input_shape=(4, 84, 84)),
            layers.Conv2D(64, 4, strides=2, activation="relu"),
            layers.Conv2D(64, 3, strides=1, activation="relu"),
            layers.Flatten(),
            layers.Dense(512, activation="relu"),
            layers.Dense(int(num_actions), activation="linear"),
        ]
    )

"""# Create Helper Functions"""
def select_epsilon_greedy_action(state, epsilon):
  """Take random action with probability epsilon, else take best action."""
  result = np.random.uniform()
  if result < epsilon:
    return env.action_space.sample() # Random action.
  else:
    qs = main_nn(state).numpy()
    return np.argmax(qs) # Greedy action for state.

"""# Set Up Function to Perform a Training Step"""
@tf.function
def train_step(states, actions, rewards, next_states, dones):
  """Perform a training iteration on a batch of data."""
  next_qs_main = main_nn(next_states)
  next_qs_argmax = tf.argmax(next_qs_main, axis=-1)
  next_action_mask = tf.one_hot(next_qs_argmax, num_actions)
  next_qs_target = target_nn(next_states)
  masked_next_qs = tf.reduce_sum(next_action_mask * next_qs_target, axis=-1)
  target = rewards + (1. - dones) * discount * masked_next_qs
  with tf.GradientTape() as tape:
    qs = main_nn(states)
    action_mask = tf.one_hot(actions, num_actions)
    masked_qs = tf.reduce_sum(action_mask * qs, axis=-1)
    loss = loss_fn(target, masked_qs)
  grads = tape.gradient(loss, main_nn.trainable_variables)
  optimizer.apply_gradients(zip(grads, main_nn.trainable_variables))
  return loss

"""# Start running the DQN algorithm and see how the algorithm learns."""
# Initialization

last_100_ep_rewards = []
# Experience replay buffers
action_history = []
state_history = []
state_next_history = []
rewards_history = []
done_history = []
episode_reward_history = []
# Maximum replay length
# Note: The Deepmind paper suggests 1000000 however this causes memory issues
max_memory_length = 100000

main_nn = create_q_model()
target_nn = create_q_model()

if resume_from_model != "":
  load_model(resume_from_model)
  epsilon = 0.01
  
# Loss function and optimizer.
loss_fn = tf.keras.losses.Huber()
optimizer = tf.keras.optimizers.Adam(learning_rate=1e-5, clipnorm=10)

# Start training.
start_time = time.time()
previous_round_time = start_time
# Initialize csv file for metrics with header row
csv_file_name = environment_name + "_" + str(int(start_time)) +'.csv'
buffer_file_name = environment_name + "_" + str(int(start_time)) +'_buffer.pickle'

with open(csv_file_name, 'w', encoding='UTF8') as fd:
  csv_data = ["episode", "cur_frame", "loss", "reward", "epsilon", "previous_round_time", "elapsed_time"]
  writer = csv.writer(fd)
  writer.writerow(csv_data)

if load_buffer:
  print(f"Loading experience replay buffer from {resume_from_buffer}")
  with open(resume_from_buffer, 'rb') as fd:
    action_history = pickle.load(fd)
    state_history = pickle.load(fd)
    state_next_history = pickle.load(fd)
    done_history = pickle.load(fd)
    rewards_history = pickle.load(fd)
else:
  print(f"Fill the experience replay buffer for {replay_buffer_size} steps")
  # First fill the Experience Replay Buffer
  while len(done_history) <= replay_buffer_size:
    state, _info = env.reset(seed=seed)
    ep_reward, done = 0, False
    while not done:
      state_in = np.expand_dims(np.array(state) / 255., axis=0)
      action = select_epsilon_greedy_action(state_in, epsilon)
      next_state, reward, done, _truncated, info = env.step(action)
      ep_reward += reward
      reward = np.sign(reward)
      
      # Save to experience replay.
      action_history.append(action)
      state_history.append(state)
      state_next_history.append(next_state)
      done_history.append(done)
      rewards_history.append(reward)
      state = next_state
      cur_frame += 1
    
  with open(buffer_file_name, 'wb') as fd:
    pickle.dump(action_history, fd)
    pickle.dump(state_history, fd)
    pickle.dump(state_next_history, fd)
    pickle.dump(done_history, fd)
    pickle.dump(rewards_history, fd)
  
# Now time for real training of the DQN
print("Start training of DQN")
for episode in range(first_episode, num_episodes + 1):
  state, _info = env.reset(seed=seed)
  ep_reward, done = 0, False
  while not done:
    state_in = np.expand_dims(np.array(state) / 255., axis=0)
    action = select_epsilon_greedy_action(state_in, epsilon)
    next_state, reward, done, _truncated, info = env.step(action)
    ep_reward += reward
    reward = np.sign(reward)

    # Save to experience replay.
    action_history.append(action)
    state_history.append(state)
    state_next_history.append(next_state)
    done_history.append(done)
    rewards_history.append(reward)

    state = next_state
    cur_frame += 1
    if epsilon > 0.01:
      epsilon -= epsilon_decay_rate

    if cur_frame % update_after_actions == 0:
      indices = np.random.choice(range(len(done_history)), size=batch_size)
      # Using list comprehension to sample from replay buffer
      states = np.array([state_history[i] for i in indices])
      next_states = np.array([state_next_history[i] for i in indices])
      rewards = [rewards_history[i] for i in indices]
      actions = [action_history[i] for i in indices]
      dones = keras.ops.convert_to_tensor(
        [float(done_history[i]) for i in indices]
      )

      states = states / 255.
      next_states = next_states / 255.
      loss = train_step(states, actions, rewards, next_states, dones)

    # Copy main_nn weights to target_nn.
    if cur_frame % update_target_network == 0:
      target_nn.set_weights(main_nn.get_weights())

    # Limit the state and reward history
    if len(rewards_history) > max_memory_length:
      del rewards_history[:1]
      del state_history[:1]
      del state_next_history[:1]
      del action_history[:1]
      del done_history[:1]

  if len(last_100_ep_rewards) == 100:
    last_100_ep_rewards = last_100_ep_rewards[1:]
  last_100_ep_rewards.append(ep_reward)

  round_time = time.time()
  previous_round_duration = round_time - previous_round_time
  previous_round_time = round_time 
  elapsed_time = round_time - start_time

  with open(csv_file_name, 'a', encoding='UTF8') as fd:
    csv_data = [episode, cur_frame, float(loss), np.mean(last_100_ep_rewards), epsilon, previous_round_time, elapsed_time]
    writer = csv.writer(fd)
    writer.writerow(csv_data)
    
  if episode % 10 == 0:
    print(f'Episode: {episode}/{num_episodes}, Epsilon: {epsilon:.3f}, '\
          f'Loss: {loss:.4f}, Return: {np.mean(last_100_ep_rewards):.2f}, Elapsed time during last round: {previous_round_time:.2f}, Elapsed time since start of training: {elapsed_time:.2f}')

  if episode > 0 and episode % 1000 == 0 and save_model:
    # save model and experience replay buffer
      model_path = environment_name + "_" + str(start_time) + "-episode-" + str(episode) + ".keras"
      main_nn.save(model_path)
      #print(f"model saved to {model_path}")

      with open(buffer_file_name, 'wb') as fd:
        pickle.dump(action_history, fd)
        pickle.dump(state_history, fd)
        pickle.dump(state_next_history, fd)
        pickle.dump(done_history, fd)
        pickle.dump(rewards_history, fd)

env.close()
