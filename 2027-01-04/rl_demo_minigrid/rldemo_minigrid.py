import gymnasium as gym

import random
from numpy import load
from numpy import save

import minigrid

import argparse
import math
import time

from rl_demo.rl_algo import RlAlgo

RANDOM_SEED = 42
OUTPUT_DIR = "outputs/"

def update_step(stdscr, episode, step, algo):
    stdscr.addstr(0, 0, '{: ^{width}}'.format('Algo: ' + algo + ' / Episode #' + str(episode) + ', step #' + str(step), width = 60))
    #stdscr.refresh()

def show_state_action(stdscr, episode, rlalgo, last_change):
    # set headings
    h = '||           ||                 Actions                ||'
    # h = '||  State | A | Q-Value ||  State | A | Q-Value ||  State | A | Q-Value ||  State | A | Q-Value  ||'
    h2= '||   States  '
    for i in range(len(rlalgo.ACTIONS)):
        h2 += '||' + 5 * ' ' + rlalgo.ACTIONS[i] + 5 * ' '
    h2 += ' ||'
    update_step(stdscr, episode, rlalgo.step_number, rlalgo.algo)
    stdscr.addstr(1, 0, '{: ^{width}}'.format('Q-Table', width = len(h)))
    stdscr.addstr(2, 0, h)
    stdscr.addstr(3, 0, h2)
    yshift = 4
    
    nb_actions = len(rlalgo.ACTIONS)
    size = int(math.sqrt(len(rlalgo.q_value[0])))
    for y in range(size):
        for x in range(size):
            for d in range(len(rlalgo.DIRECTIONS)): 
                    j = (y * size + x ) * len(rlalgo.DIRECTIONS) + d + yshift 
                    s = '||{0: ^8} {1: ^2}||'.format(str((x, y)), rlalgo.DIRECTIONS[d])
                    for a in range(nb_actions):
                        q = rlalgo.q_value[a][y * size + x][d]
                        # s = '||{0: ^8}|{1: ^8}|{2: ^6}|{3:.8f}  ||'.format(str((x, y)), a, d, values[a][y * size + x][d])
                        s_q = ' {0:.8f} ||'.format(q)
                        s += s_q
                    if last_change != None and d == last_change[2] and y*size+x == last_change[1]:
                        stdscr.addstr(j, 0, s, curses.color_pair(2))
                    # col = 1
                    # if last_change != None and a == last_change[0] and d == last_change[2] and y*size+x == last_change[1]:
                    #    col = 2
                    # elif q != 0:
                    #     col = 3
                    elif last_change == None:
                        stdscr.addstr(j, 0, s, curses.color_pair(1))
                    # stdscr.addstr(j, d * 24 + len(s), s_q, curses.color_pair(col))
                    # stdscr.addstr(j, d * 24 + len(s) + len(s_q), s_close, curses.color_pair(1))
    #stdscr.refresh()
    
def show_per_direction(stdscr, episode, rlalgo, last_change):
    # set headings
    h = '||  State | A | Q-Value ||  State | A | Q-Value ||  State | A | Q-Value ||  State | A | Q-Value  ||'
    h2= ''
    for i in range(len(rlalgo.DIRECTIONS)):
        h2 += '||' + 10 * ' ' + rlalgo.DIRECTIONS[i] + 11 * ' '
    h2 += ' ||'
    update_step(stdscr, episode, rlalgo.step_number, rlalgo.algo)
    stdscr.addstr(1, 0, '{: ^{width}}'.format('Q-Table', width = len(h)))
    stdscr.addstr(2, 0, h)
    stdscr.addstr(3, 0, h2)
    yshift = 4
    
    nb_actions = len(rlalgo.ACTIONS)
    size = int(math.sqrt(len(rlalgo.q_value[0])))
    for d in range(len(rlalgo.DIRECTIONS)): 
        for a in range(nb_actions): # action
            for y in range(size):
                for x in range(size):
                    j = (y * size + x ) * nb_actions + a + yshift 
                    q = rlalgo.q_value[a][y * size + x][d]
                    # s = '||{0: ^8}|{1: ^8}|{2: ^6}|{3:.8f}  ||'.format(str((x, y)), a, d, values[a][y * size + x][d])
                    s = '||{0: ^8}| {1: ^2}|'.format(str((x, y)), rlalgo.ACTIONS[a])
                    s_q = ' {0:.6f}'.format(q)
                    s_close = ' ||'
                    col = 1
                    if last_change != None and a == last_change[0] and d == last_change[2] and y*size+x == last_change[1]:
                       col = 2
                    elif q != 0:
                        col = 3
                    stdscr.addstr(j, d * 24, s, curses.color_pair(1))
                    stdscr.addstr(j, d * 24 + len(s), s_q, curses.color_pair(col))
                    stdscr.addstr(j, d * 24 + len(s) + len(s_q), s_close, curses.color_pair(1))
    stdscr.refresh()
    
def show_per_action(stdscr, episode, rlalgo, last_change):
    # set headings
    h = '||  State | Action | Dir. | Q-Value   ||  State | Action | Dir. | Q-Value   ||  State | Action | Dir. | Q-Value   ||'
    update_step(stdscr, episode, rlalgo.step_number, rlalgo.algo)
    stdscr.addstr(1, 0, '{: ^{width}}'.format('Q-Table', width = len(h)))
    stdscr.addstr(2, 0, h)
    yshift = 3
    
    nb_actions = len(rlalgo.ACTIONS)
    size = int(math.sqrt(len(rlalgo.q_value[0])))
    for a in range(nb_actions): 
        for d in range(len(rlalgo.DIRECTIONS)):
            for y in range(size):
                for x in range(size):
                    j = y * size + x + yshift + d * size * size
                    
                    q = rlalgo.q_value[a][y * size + x][d]
                    # s = '||{0: ^8}|{1: ^8}|{2: ^6}|{3:.8f}  ||'.format(str((x, y)), a, d, values[a][y * size + x][d])
                    s = '||{0: ^8}|{1: ^8}|{2: ^6}|'.format(str((x, y)), rlalgo.ACTIONS[a], rlalgo.DIRECTIONS[d])
                    s_q = '{0:.8f}'.format(q)
                    s_close = ' ||'
                    col = 1
                    if last_change != None and a == last_change[0] and d == last_change[2] and y*size+x == last_change[1]:
                       col = 2
                    elif q != 0:
                        col = 3
                    stdscr.addstr(j, a * 38, s, curses.color_pair(1))
                    stdscr.addstr(j, a * 38 + len(s), s_q, curses.color_pair(col))
                    stdscr.addstr(j, a * 38 + len(s) + len(s_q), s_close, curses.color_pair(1))
    stdscr.refresh()

              
def show_per_cell(stdscr, episode, rlalgo, last_change):
    h = '||  State | Action | Dir. | Q-Value   ||  State | Action | Dir. | Q-Value   ||  State | Action | Dir. | Q-Value   ||'
    update_step(stdscr, episode, rlalgo.step_number, rlalgo.algo)
    stdscr.addstr(1, 0, '{: ^{width}}'.format('Q-Table', width = len(h)))
    stdscr.addstr(2, 0, h)
    yshift = 3
    
    nb_actions = len(rlalgo.ACTIONS)
    size = int(math.sqrt(len(rlalgo.q_value[0])))
    for y in range(size):
        for x in range(size):
            for a in range(nb_actions): # action
                for d in range(len(rlalgo.DIRECTIONS)):
                    j = (y * size + x) * len(rlalgo.DIRECTIONS) + yshift + d
                    q = rlalgo.q_value[a][y * size + x][d]
                    # s = '||{0: ^8}|{1: ^8}|{2: ^6}|{3:.8f}  ||'.format(str((x, y)), a, d, values[a][y * size + x][d])
                    s = '||{0: ^8}|{1: ^8}|{2: ^6}|'.format(str((x, y)), rlalgo.ACTIONS[a], rlalgo.DIRECTIONS[d])
                    s_q = '{0:.8f}'.format(q)
                    s_close = ' ||'
                    col = 1
                    if last_change != None and a == last_change[0] and d == last_change[2] and y*size+x == last_change[1]:
                       col = 2
                    elif q != 0:
                        col = 3
                    stdscr.addstr(j, a * 38, s, curses.color_pair(1))
                    stdscr.addstr(j, a * 38 + len(s), s_q, curses.color_pair(col))
                    stdscr.addstr(j, a * 38 + len(s) + len(s_q), s_close, curses.color_pair(1))
    stdscr.refresh()

def run_experiment(stdscr, grid_size, rendering_mode, display_q_table, algo, nb_episodes, seed = RANDOM_SEED, gamma = 0.9, alpha = 0.3):
    # env = RLDemo("Empty", grid_size)
    env_name = 'MiniGrid-Empty-' + str(grid_size + 2) + 'x' + str(grid_size + 2) + '-v0'

    print("Running experiment on environment {} with algorithm {} for {} episodes. Hyperparameters are alpha = {}, gamma = {} with seed = {}".format(env_name, algo, nb_episodes, alpha, gamma, seed))
    
    env = gym.make(env_name,render_mode = rendering_mode)
    env.reset(seed = seed)

    algo = args.algorithm

    rlalgo = RlAlgo(env, grid_size, algo, nb_episodes, gamma, alpha)

    # display_func = show_per_direction
    display_func = show_state_action
    #display_func = show_per_cell
    #display_func = show_per_action
    
    for episode in range(nb_episodes):
        # random spawn
        rlalgo.start_episode(episode)
        if display_q_table:
            display_func(stdscr, episode + 1, rlalgo, None)
            
        terminated, truncated = False, False
        while not (terminated or truncated):
            if display_q_table:
                update_step(stdscr, episode + 1, rlalgo.step_number, rlalgo.algo)
                
            # only algoriutm related line in this while loop, the rest is only to display tables of q-values and some UI stuff    
            update_q_table, terminated, truncated = rlalgo.step()
            
            if display_q_table:
                # stdscr.addstr(45, 0, "agent pos = {} dir = {} action = {}".format(rlalgo.env.unwrapped.agent_pos, rlalgo.direction, rlalgo.action))
                try:
                    char = stdscr.getkey()
                    stdscr.nodelay(False)
                    
                    if char == ' ' or char == '\n':
                        stdscr.addstr(rlalgo.grid_size * rlalgo.grid_size * len(rlalgo.DIRECTIONS) + 6, 0, '** PAUSE **')
                        # stdscr.refresh()
                        stdscr.getkey()
                        stdscr.nodelay(True)
                        stdscr.addstr(rlalgo.grid_size * rlalgo.grid_size * len(rlalgo.DIRECTIONS) + 6, 0, ' ' * 20)
                        # stdscr.refresh()
                        
                except curses.error:
                    # This is normal when no key is pressed in nodelay mode
                    pass

            if display_q_table and update_q_table:
                display_func(stdscr, rlalgo.episode + 1, rlalgo, (rlalgo.action, rlalgo.position, rlalgo.direction)) 
        if display_q_table:
            stdscr.addstr(rlalgo.grid_size * rlalgo.grid_size * len(rlalgo.DIRECTIONS) + 5, 0, 'Epsilon {:.8f}'.format(rlalgo.epsilon))
            stdscr.addstr(rlalgo.grid_size * rlalgo.grid_size * len(rlalgo.DIRECTIONS) + 6, 0, 'Total reward {:.8f}'.format(rlalgo.total_reward[episode]))
    if display_q_table:        
        stdscr.nodelay(False)
        stdscr.getkey()
        stdscr.addstr(rlalgo.grid_size * rlalgo.grid_size * len(rlalgo.DIRECTIONS) + 6, 0, 'Experiment is finished, press any key to exit.')

    env.close()
    return rlalgo, env_name

def run_multiple_experiments(stdscr):
    start_time = time.time()
    files = []
    for algo in ["Q-Learning", "SARSA"]:
        for seed in 42, 100, 150, 420:
            for gamma in range(1, 10):
                for alpha in range(1, 10):
                    print("running experiment with alpha = {}, gamma = {} with algo {} and seed {}".format(alpha, gamma, algo, seed))
                    total_reward, env_name = run_experiment(None, args.grid_size, None, False, algo, args.episodes, seed, gamma / 10, alpha / 10)
                    filename = OUTPUT_DIR + str(start_time) + "_" + env_name + "-" + algo + "-" + str(alpha/10) + "-" + str(gamma/10) + "-" + str(seed) + "-episode-" + str(args.episodes) + ".npy"
                    save(filename, total_reward)
                    files.append(filename)
    return files

def plot_runs(files):
    # import matplotlib.pyplot as plt
    import seaborn as sns
    import numpy as np
    #plt.rcParams['figure.figsize'] = [100, 100] 
    for f in files:
        t = f.split('-')
        algo = t[4]
        if algo == "SARSA":
            alpha = float(t[5])
            gamma = float(t[6])
            seed = int(t[7])
        else:
            algo = "Q-Learning"
            alpha = float(t[6])
            gamma = float(t[7])
            seed = int(t[8])
            
        # print(algo, gamma, alpha, seed)
        total_reward = load(OUTPUT_DIR + f)
        print(f, total_reward)
        episodes = np.arange(1, len(total_reward) + 1)
        # plt.plot(episodes, total_reward, label = "a=" + str(alpha) + ",g="+str(gamma))
        p =sns.lineplot(data = total_reward, x=episodes)
        fig = p.get_figure()

    fig.savefig("madre.pdf")
    fig.legend()
    fig.show()

def main(stdscr):
    if args.visualize:
        print("Visualize mode")
        from os import listdir
        from os.path import isfile, join
        files = [f for f in listdir(OUTPUT_DIR) if isfile(join(OUTPUT_DIR, f)) and ".npy" in f]
        if len(files) == 0:
            print("No file to visualize")
            exit(1)
        plot_runs(files)
        exit(0)
             
    rendering_mode = None
    if args.render == True:
        rendering_mode = "human"

    display_q_table = False
    if args.qtable == True:
        display_q_table = True

        # ncurses stuff
        stdscr.clear()
        curses.start_color()
        curses.use_default_colors()
        curses.init_pair(1, 7, -1) # white
        curses.init_pair(2, 6, -1) # light green
        # curses.init_pair(1, 15, -1) # white
        # curses.init_pair(2, 10, -1) # light green
        curses.init_pair(3, 2, -1) # green
        curses.resize_term(100, 200)
        stdscr.nodelay(True)

    if args.multiple:
        files = run_multiple_experiments(stdscr)
        # plot_runs(files)
        return
    
    algo = args.algorithm
    start_time = time.time()
    rlalgo, env_name = run_experiment(stdscr, args.grid_size, rendering_mode, display_q_table, algo, args.episodes)
    filename = OUTPUT_DIR + str(start_time) + "_" + env_name + "-" + rlalgo.algo + "-" + str(rlalgo.alpha) + "-" + str(rlalgo.gamma) + "-" + str(rlalgo.seed) + "-episode-" + str(rlalgo.episode + 1) + ".npy"
    save(filename, rlalgo.total_reward)
    exit(0)


        #print(total_reward[episode])
        # save("q_learning_reward100.npy",total_reward)

        # q_values = load('q_values.npy')
        # print(q_values)
        # env.reset()
        # while True:
        #     position=(env.agent_pos[0]-1)*3+(env.agent_pos[1]-1)
        #     direction=env.agent_dir
        #     action=take_action(q_values[:,position,direction],0)
        #     observation, reward, terminated, truncated, info=env.step(action)
        #     if terminated:
        #         break


        
    #     # print(pos)
    # # action value for each coordinate and each direction is a state and actions are turn right, turn left and move forward.
    # # get coordinate and direction
    env.close()

if __name__== "__main__":
    valid_sizes = [3, 4, 6, 14]
    valid_algorithms = ["Q-Learning", "SARSA"]
    parser = argparse.ArgumentParser()
    parser.add_argument('-s', '--grid_size', type = int, choices=valid_sizes, help = 'Size of sides of the grid', default = 3)
    parser.add_argument('-a', '--algorithm', type = str, choices=valid_algorithms, help = 'Algorithm to train', default = valid_algorithms[0])
    parser.add_argument('-r', '--render', help = 'Turn rendering ON', action = "store_true")
    parser.add_argument('-q', '--qtable', help = 'Set display of Q-Table to ON', action = "store_true")
    parser.add_argument('-e', '--episodes', type = int, help='Nb of episodes for training', default = 150)
    parser.add_argument('-m', '--multiple', help = 'Run multiple experiences', action = "store_true")
    parser.add_argument('-v', '--visualize', help = 'Vizualize experiments', action = "store_true")
    args = parser.parse_args()

    if args.qtable == True:
        import curses
        curses.wrapper(main)
    else:
        main(None)
        


"""
          Algo: Q-Learning / Episode #300, step #5
                         Q-Table
||           ||                 Actions                ||
||   States  ||     <-     ||     ->     ||     F      ||
|| (0, 0)  > || 0.40386079 || 0.36872114 || 0.62600960 ||
|| (0, 0)  V || 0.50970872 || 0.08784619 || 0.16751670 ||
|| (0, 0)  < || 0.19811119 || 0.35985660 || 0.15301173 ||
|| (0, 0)  ^ || 0.22390431 || 0.49904797 || 0.32404003 ||
|| (1, 0)  > || 0.49659155 || 0.44472680 || 0.69583965 ||
|| (1, 0)  V || 0.52490162 || 0.26276197 || 0.22802593 ||
|| (1, 0)  < || 0.23744068 || 0.44989294 || 0.14384309 ||
|| (1, 0)  ^ || 0.15734261 || 0.60547603 || 0.43443115 ||
|| (2, 0)  > || 0.58130327 || 0.77339012 || 0.67580222 ||
|| (2, 0)  V || 0.64924785 || 0.57776227 || 0.85945436 ||
|| (2, 0)  < || 0.71603633 || 0.44955808 || 0.22336980 ||
|| (2, 0)  ^ || 0.42985789 || 0.67141931 || 0.37594034 ||
|| (0, 1)  > || 0.00379840 || 0.07903824 || 0.00000000 ||
|| (0, 1)  V || 0.01660871 || 0.02564906 || 0.34567402 ||
|| (0, 1)  < || 0.15248816 || 0.02027131 || 0.00359611 ||
|| (0, 1)  ^ || 0.01830522 || 0.01859697 || 0.07152513 ||
|| (1, 1)  > || 0.00772512 || 0.06297264 || 0.14730842 ||
|| (1, 1)  V || 0.03977327 || 0.07464371 || 0.42360820 ||
|| (1, 1)  < || 0.17707561 || 0.06741424 || 0.05146112 ||
|| (1, 1)  ^ || 0.03003990 || 0.00208578 || 0.17012516 ||
|| (2, 1)  > || 0.31404627 || 0.82909067 || 0.55423937 ||
|| (2, 1)  V || 0.71116759 || 0.59918531 || 0.95499380 ||
|| (2, 1)  < || 0.78363638 || 0.29722942 || 0.06466920 ||
|| (2, 1)  ^ || 0.51895427 || 0.32074243 || 0.00352698 ||
|| (0, 2)  > || 0.21052310 || 0.22193309 || 0.60568083 ||
|| (0, 2)  V || 0.48039841 || 0.16626068 || 0.28744689 ||
|| (0, 2)  < || 0.28066702 || 0.08714771 || 0.12769263 ||
|| (0, 2)  ^ || 0.12953750 || 0.37137630 || 0.02220278 ||
|| (1, 2)  > || 0.25212778 || 0.30798782 || 0.86451942 ||
|| (1, 2)  V || 0.65757935 || 0.11448961 || 0.16037699 ||
|| (1, 2)  < || 0.29094006 || 0.03760656 || 0.04949890 ||
|| (1, 2)  ^ || 0.01033306 || 0.41832892 || 0.03254176 ||
|| (2, 2)  > || 0.00000000 || 0.00000000 || 0.00000000 ||
|| (2, 2)  V || 0.00000000 || 0.00000000 || 0.00000000 ||
|| (2, 2)  < || 0.00000000 || 0.00000000 || 0.00000000 ||
|| (2, 2)  ^ || 0.00000000 || 0.00000000 || 0.00000000 ||

Epsilon 0.01000000
Total reward 0.95500000

            Algo: SARSA / Episode #300, step #6
                         Q-Table
||           ||                 Actions                ||
||   States  ||     <-     ||     ->     ||     F      ||
|| (0, 0)  > || 0.03219196 || 0.55860348 || 0.02420547 ||
|| (0, 0)  V || 0.28516506 || 0.05608322 || 0.62067059 ||
|| (0, 0)  < || 0.30576421 || 0.00596048 || 0.01038316 ||
|| (0, 0)  ^ || 0.08505487 || 0.00157512 || 0.00129489 ||
|| (1, 0)  > || 0.00443498 || 0.00000006 || 0.07495509 ||
|| (1, 0)  V || 0.00000031 || 0.01255721 || 0.27276377 ||
|| (1, 0)  < || 0.05128451 || 0.00000226 || 0.01084815 ||
|| (1, 0)  ^ || 0.02857189 || 0.00000021 || 0.01117086 ||
|| (2, 0)  > || 0.00042174 || 0.21687703 || 0.03524800 ||
|| (2, 0)  V || 0.00000000 || 0.00012573 || 0.52984372 ||
|| (2, 0)  < || 0.00000000 || 0.00022817 || 0.00000000 ||
|| (2, 0)  ^ || 0.00006161 || 0.00615735 || 0.00002376 ||
|| (0, 1)  > || 0.00076176 || 0.33110123 || 0.14708465 ||
|| (0, 1)  V || 0.14931665 || 0.10917286 || 0.68963400 ||
|| (0, 1)  < || 0.21963516 || 0.00088453 || 0.02192669 ||
|| (0, 1)  ^ || 0.02575993 || 0.03687667 || 0.00000476 ||
|| (1, 1)  > || 0.00335623 || 0.34314127 || 0.02846654 ||
|| (1, 1)  V || 0.01937782 || 0.00042076 || 0.43497661 ||
|| (1, 1)  < || 0.16292107 || 0.00000000 || 0.00130107 ||
|| (1, 1)  ^ || 0.02551103 || 0.11028712 || 0.00000000 ||
|| (2, 1)  > || 0.00417865 || 0.23142547 || 0.03158465 ||
|| (2, 1)  V || 0.04031575 || 0.03906476 || 0.88808261 ||
|| (2, 1)  < || 0.11312443 || 0.00006525 || 0.00076878 ||
|| (2, 1)  ^ || 0.00046569 || 0.04007064 || 0.00074769 ||
|| (0, 2)  > || 0.16814765 || 0.22435990 || 0.85140000 ||
|| (0, 2)  V || 0.76626000 || 0.16080007 || 0.13130389 ||
|| (0, 2)  < || 0.51100116 || 0.11804041 || 0.17034174 ||
|| (0, 2)  ^ || 0.04689406 || 0.45248756 || 0.00736612 ||
|| (1, 2)  > || 0.46784585 || 0.31596749 || 0.94600000 ||
|| (1, 2)  V || 0.50503766 || 0.07991653 || 0.32886198 ||
|| (1, 2)  < || 0.20571295 || 0.00000000 || 0.00006572 ||
|| (1, 2)  ^ || 0.00085853 || 0.71934447 || 0.02449439 ||
|| (2, 2)  > || 0.00000000 || 0.00000000 || 0.00000000 ||
|| (2, 2)  V || 0.00000000 || 0.00000000 || 0.00000000 ||
|| (2, 2)  < || 0.00000000 || 0.00000000 || 0.00000000 ||
|| (2, 2)  ^ || 0.00000000 || 0.00000000 || 0.00000000 ||

Epsilon 0.01000000
Total reward 0.94600000

"""
