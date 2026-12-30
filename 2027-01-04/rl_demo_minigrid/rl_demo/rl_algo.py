import numpy as np 

EPSILON_MIN = 0.01

def qlearning_update_q_value(rlalgo, reward, new_position, new_direction, _):
    # print(rlalgo.position)
    error = (reward + rlalgo.gamma * (max(rlalgo.q_value[:, new_position, new_direction])) - rlalgo.q_value[rlalgo.action, rlalgo.position, rlalgo.direction])
    rlalgo.q_value[rlalgo.action, rlalgo.position, rlalgo.direction] += rlalgo.alpha * error
    if error:
        return True
    return False

def sarsa_update_q_value(rlalgo, reward, new_position, new_direction, new_action):
    rlalgo.q_value[rlalgo.action, rlalgo.position, rlalgo.direction] = (1 - rlalgo.alpha) * rlalgo.q_value[rlalgo.action, rlalgo.position, rlalgo.direction] + rlalgo.alpha * (reward + rlalgo.gamma * rlalgo.q_value[new_action, new_position, new_direction])
    return True

class RlAlgo:

    def __init__(self, env, grid_size, algo, nb_episodes, gamma, alpha, seed = 42):
        # self.env_name = 'MiniGrid-' + env_name + '-' + str(size + 2) + 'x' + str(size + 2) + '-v0'
        # self.env = gym.make(env_name,render_mode = rendering_mode)
        # self.env.reset(seed = seed)
        self.ACTIONS = ['<-', '->', 'F']
        # from Minigrid code
        self.DIRECTIONS = {0: ">", 1: "V", 2: "<", 3: "^"}
        
        self.env = env
        # self.action = None
        self.nb_episodes = nb_episodes
        self.epsilon = 1
        self.epsilon_decay = 0.01
        self.grid_size = grid_size
        self.seed = seed
        self.alpha = alpha
        self.gamma = gamma
        self.algo = algo
        if self.algo == "Q-Learning":
            self.impl = qlearning_update_q_value
        elif self.algo == "SARSA":
            self.impl = sarsa_update_q_value
        self.q_value = np.zeros((len(self.ACTIONS), self.grid_size * self.grid_size, len(self.DIRECTIONS)))
        self.total_reward = np.zeros(self.nb_episodes)

    def take_action(self, q_value):
        p = np.random.random()
        if p < self.epsilon:
            # random action
            return np.random.randint(0, len(self.ACTIONS))
        else:
            # apply policy
            return np.argmax(q_value)
        
    def start_episode(self, episode):
        obs, _ = self.env.reset(seed = self.seed)
        # exploration vs exploitation decay
        self.epsilon -= self.epsilon_decay
        if self.epsilon < EPSILON_MIN:
            self.epsilon = EPSILON_MIN
        # to remember visited state and to udpate the total return for action and state pair
        # self.terminated = False
        # self.truncated = False
        self.position = (self.env.unwrapped.agent_pos[0] - 1) * self.grid_size + (self.env.unwrapped.agent_pos[1] - 1)
        self.direction = self.env.unwrapped.agent_dir
        self.action = self.take_action(self.q_value[:, self.position, self.direction])
        #  all the reward obtained in all the episodes
        self.step_number = 0
        self.episode = episode

    def step(self):
        self.step_number += 1
        
        self.position = (self.env.unwrapped.agent_pos[1] - 1) * self.grid_size + (self.env.unwrapped.agent_pos[0] - 1)
        self.direction = self.env.unwrapped.agent_dir
        # pos = self.env.unwrapped.agent_pos

        _, reward, terminated, truncated, _ = self.env.step(self.action)
        # updating total return received from state action pair
        self.total_reward[self.episode] += reward
        
        # update step toward actual action value using episodes of experience
        new_position = (self.env.unwrapped.agent_pos[1] - 1) * self.grid_size + (self.env.unwrapped.agent_pos[0] - 1)
        new_direction = self.env.unwrapped.agent_dir        
        new_action = self.take_action(self.q_value[:, new_position, new_direction])
        
        update_q_table = self.impl(self, reward, new_position, new_direction, new_action)
       
        self.action = new_action
        
        return update_q_table, terminated, truncated
    
if __name__ == "__main__":
    main()    
