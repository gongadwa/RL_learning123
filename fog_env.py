import numpy as np
import random
import math
import queue

class Offload:
    """
    Offload 类模拟了移动边缘计算（MEC）环境，包括IoT设备、Fog节点（边缘服务器）以及任务的产生、传输和处理过程。
    """

    def __init__(self, num_iot, num_fog, num_time, max_delay, task_arrive_prob):
        """
        初始化环境参数。
        :param num_iot: IoT设备数量
        :param num_fog: Fog节点数量
        :param num_time: 模拟的总时间步数
        :param max_delay: 任务允许的最大延迟
        :param task_arrive_prob: 任务到达概率
        """

        # INPUT DATA
        self.n_iot = num_iot
        self.n_fog = num_fog
        self.n_time = num_time
        self.duration = 0.1  # 每个时间步的时长（秒）

        # test
        self.drop_trans_count = 0
        self.drop_fog_count = 0
        self.drop_iot_count = 0

        # CONSIDER A SCENARIO RANDOM IS NOT GOOD
        # LOCAL CAP SHOULD NOT BE TOO SMALL, OTHERWISE, THE STATE MATRIX IS TOO LARGE (EXCEED THE MAXIMUM)
        # SHOULD NOT BE LESS THAN ONE
        # 初始化计算和传输能力
        self.comp_cap_iot = 2.5 * np.ones(self.n_iot) * self.duration  # IoT设备本地计算能力 (Gigacycles per second * duration)
        self.comp_cap_fog = 41.8 * np.ones([self.n_fog]) * self.duration  # Fog节点计算能力 (Gigacycles per second * duration)
        self.tran_cap_iot = 14 * np.ones([self.n_iot, self.n_fog]) * self.duration  # 传输能力 (Mbps * duration)
        self.comp_density = 0.297 * np.ones([self.n_iot])  # 计算密度 (Gigacycles per Mbits)，即处理1Mbits数据需要的计算周期数
        self.max_delay = max_delay # 最大延迟（时间步）

        # BITARRIVE_SET (MARKOVIAN)
        # 任务到达设置
        self.task_arrive_prob = task_arrive_prob # 0.3
        self.max_bit_arrive = 5 # Mbits
        self.min_bit_arrive = 2 # Mbits
        self.bitArrive_set = np.arange(self.min_bit_arrive, self.max_bit_arrive, 0.1)
        self.bitArrive = np.zeros([self.n_time, self.n_iot])

        # ACTION: 0, local; 1, fog 0; 2, fog 1; ...; n, fog n - 1
        # 动作空间：0表示本地处理，1到n_fog表示卸载到对应的Fog节点
        self.n_actions = 1 + num_fog
        # STATE: [A, t^{comp}, t^{tran}, [B^{fog}]]
        # 状态空间特征数量：任务大小 + 本地计算队列时间 + 传输队列时间 + 各Fog节点的负载
        self.n_features = 1 + 1 + 1 + num_fog
        # LSTM STATE
        self.n_lstm_state = self.n_fog  # [fog1, fog2, ...., fogn]

        # TIME COUNT
        self.time_count = int(0)

        # QUEUE INITIALIZATION: size -> task size; time -> arrive time
        # 队列初始化
        self.Queue_iot_comp = list() # 本地计算队列
        self.Queue_iot_tran = list() # 传输队列
        self.Queue_fog_comp = list() # Fog计算队列

        for iot in range(self.n_iot):
            self.Queue_iot_comp.append(queue.Queue())
            self.Queue_iot_tran.append(queue.Queue())
            self.Queue_fog_comp.append(list())
            for fog in range(self.n_fog):
                self.Queue_fog_comp[iot].append(queue.Queue())

        # QUEUE INFO INITIALIZATION
        # 队列信息初始化，用于状态观测
        self.t_iot_comp = - np.ones([self.n_iot]) # 预计本地计算完成时间
        self.t_iot_tran = - np.ones([self.n_iot]) # 预计传输完成时间
        self.b_fog_comp = np.zeros([self.n_iot, self.n_fog]) # Fog节点的积压任务量

        # TASK INDICATOR
        # 任务处理状态指示器
        self.task_on_process_local = list()
        self.task_on_transmit_local = list()
        self.task_on_process_fog = list()
        self.fog_iot_m = np.zeros(self.n_fog) # 连接到每个Fog节点的IoT设备数量
        self.fog_iot_m_observe = np.zeros(self.n_fog)

        for iot in range(self.n_iot):
            self.task_on_process_local.append({'size': np.nan, 'time': np.nan, 'remain': np.nan})
            self.task_on_transmit_local.append({'size': np.nan, 'time': np.nan,
                                                'fog': np.nan, 'remain': np.nan})
            self.task_on_process_fog.append(list())
            for fog in range(self.n_fog):
                self.task_on_process_fog[iot].append({'size': np.nan, 'time': np.nan, 'remain': np.nan})

        # TASK DELAY
        # 记录延迟和丢包情况
        self.process_delay = np.zeros([self.n_time, self.n_iot])    # total delay
        self.process_delay_unfinish_ind = np.zeros([self.n_time, self.n_iot])  # unfinished indicator
        self.process_delay_trans = np.zeros([self.n_time, self.n_iot])  # transmission delay (if applied)

        self.fog_drop = np.zeros([self.n_iot, self.n_fog])

    # reset the network scenario
    def reset(self, bitArrive):
        """
        重置环境，开始新的回合。
        :param bitArrive: 预先生成的任务到达序列
        :return: 初始观测状态和LSTM状态
        """

        # test
        self.drop_trans_count = 0
        self.drop_fog_count = 0
        self.drop_iot_count = 0

        # BITRATE
        self.bitArrive = bitArrive

        # TIME COUNT
        self.time_count = int(0)

        # QUEUE INITIALIZATION
        # 重置所有队列
        self.Queue_iot_comp = list()
        self.Queue_iot_tran = list()
        self.Queue_fog_comp = list()

        for iot in range(self.n_iot):
            self.Queue_iot_comp.append(queue.Queue())
            self.Queue_iot_tran.append(queue.Queue())
            self.Queue_fog_comp.append(list())
            for fog in range(self.n_fog):
                self.Queue_fog_comp[iot].append(queue.Queue())

        # QUEUE INFO INITIALIZATION
        self.t_iot_comp = - np.ones([self.n_iot])
        self.t_iot_tran = - np.ones([self.n_iot])
        self.b_fog_comp = np.zeros([self.n_iot, self.n_fog])

        # TASK INDICATOR
        self.task_on_process_local = list()
        self.task_on_transmit_local = list()
        self.task_on_process_fog = list()

        for iot in range(self.n_iot):
            self.task_on_process_local.append({'size': np.nan, 'time': np.nan, 'remain': np.nan})
            self.task_on_transmit_local.append({'size': np.nan, 'time': np.nan,
                                                'fog': np.nan, 'remain': np.nan})
            self.task_on_process_fog.append(list())
            for fog in range(self.n_fog):
                self.task_on_process_fog[iot].append({'size': np.nan, 'time': np.nan, 'remain': np.nan})

        # TASK DELAY
        self.process_delay = np.zeros([self.n_time, self.n_iot])
        self.process_delay_unfinish_ind = np.zeros([self.n_time, self.n_iot])  # unfinished indicator
        self.process_delay_trans = np.zeros([self.n_time, self.n_iot])  # transmission delay (if applied)

        self.fog_drop = np.zeros([self.n_iot, self.n_fog])

        # INITIAL
        # 生成初始观测状态
        observation_all = np.zeros([self.n_iot, self.n_features])
        for iot_index in range(self.n_iot):
            # observation is zero if there is no task arrival
            if self.bitArrive[self.time_count, iot_index] != 0:
                # state [A, B^{comp}, B^{tran}, [B^{fog}]]
                observation_all[iot_index, :] = np.hstack([
                    self.bitArrive[self.time_count, iot_index], self.t_iot_comp[iot_index],
                    self.t_iot_tran[iot_index],
                    np.squeeze(self.b_fog_comp[iot_index, :])])

        lstm_state_all = np.zeros([self.n_iot, self.n_lstm_state])

        return observation_all, lstm_state_all

    # perform action, observe state and delay (several steps later)
    def step(self, action):
        """
        执行动作，推进环境时间步，并返回新的观测状态、LSTM状态和是否结束标志。
        :param action: 所有IoT设备的动作列表
        :return: observation_all_, lstm_state_all_, done
        """

        # EXTRACT ACTION FOR EACH IOT
        # 提取每个IoT设备的动作
        iot_action_local = np.zeros([self.n_iot], np.int32)
        iot_action_fog = np.zeros([self.n_iot], np.int32)
        for iot_index in range(self.n_iot):
            iot_action = action[iot_index]
            iot_action_fog[iot_index] = int(iot_action - 1)
            if iot_action == 0:
                iot_action_local[iot_index] = 1

        # COMPUTATION QUEUE UPDATE ===================
        # 更新本地计算队列
        for iot_index in range(self.n_iot):

            iot_bitarrive = np.squeeze(self.bitArrive[self.time_count, iot_index])
            iot_comp_cap = np.squeeze(self.comp_cap_iot[iot_index])
            iot_comp_density = self.comp_density[iot_index]

            # INPUT
            # 如果动作是本地处理，将任务加入本地计算队列
            if iot_action_local[iot_index] == 1:
                tmp_dict = {'size': iot_bitarrive, 'time': self.time_count}
                self.Queue_iot_comp[iot_index].put(tmp_dict)

            # TASK ON PROCESS
            # 如果当前没有任务在处理，且队列不为空，从队列取出一个任务开始处理
            if math.isnan(self.task_on_process_local[iot_index]['remain']) \
                    and (not self.Queue_iot_comp[iot_index].empty()):
                while not self.Queue_iot_comp[iot_index].empty():
                    # only put the non-zero task to the processor
                    get_task = self.Queue_iot_comp[iot_index].get()
                    # since it is at the beginning of the time slot, = self.max_delay is acceptable
                    if get_task['size'] != 0:
                        # 检查任务是否超时
                        if self.time_count - get_task['time'] + 1 <= self.max_delay:
                            self.task_on_process_local[iot_index]['size'] = get_task['size']
                            self.task_on_process_local[iot_index]['time'] = get_task['time']
                            self.task_on_process_local[iot_index]['remain'] \
                                = self.task_on_process_local[iot_index]['size']
                            break
                        else:
                            # 任务超时，记录延迟和未完成标志
                            self.process_delay[get_task['time'], iot_index] = self.max_delay
                            self.process_delay_unfinish_ind[get_task['time'], iot_index] = 1

            # PROCESS
            # 处理当前任务
            if self.task_on_process_local[iot_index]['remain'] > 0:
                self.task_on_process_local[iot_index]['remain'] = \
                    self.task_on_process_local[iot_index]['remain'] - iot_comp_cap / iot_comp_density
                # if no remain, compute processing delay
                # 如果任务处理完成
                if self.task_on_process_local[iot_index]['remain'] <= 0:
                    self.process_delay[self.task_on_process_local[iot_index]['time'], iot_index] \
                        = self.time_count - self.task_on_process_local[iot_index]['time'] + 1
                    self.task_on_process_local[iot_index]['remain'] = np.nan
                # 如果任务处理超时
                elif self.time_count - self.task_on_process_local[iot_index]['time'] + 1 == self.max_delay:
                    self.process_delay[self.task_on_process_local[iot_index]['time'], iot_index] = self.max_delay
                    self.process_delay_unfinish_ind[self.task_on_process_local[iot_index]['time'], iot_index] = 1
                    self.task_on_process_local[iot_index]['remain'] = np.nan

                    self.drop_iot_count = self.drop_iot_count + 1

            # OTHER INFO self.t_iot_comp[iot_index]
            # update self.t_iot_comp[iot_index] only when iot_bitrate != 0
            # 更新预计本地计算完成时间（用于状态观测）
            if iot_bitarrive != 0:
                tmp_tilde_t_iot_comp = np.max([self.t_iot_comp[iot_index] + 1, self.time_count])
                self.t_iot_comp[iot_index] = np.min([tmp_tilde_t_iot_comp
                                                    + math.ceil(iot_bitarrive * iot_action_local[iot_index]
                                                     / (iot_comp_cap / iot_comp_density)) - 1,
                                                    self.time_count + self.max_delay - 1])

        # FOG QUEUE UPDATE =========================
        # 更新Fog计算队列
        for iot_index in range(self.n_iot):

            iot_comp_density = self.comp_density[iot_index]

            for fog_index in range(self.n_fog):

                # TASK ON PROCESS
                # 如果当前没有任务在Fog处理，且队列不为空，取出一个任务
                if math.isnan(self.task_on_process_fog[iot_index][fog_index]['remain']) \
                        and (not self.Queue_fog_comp[iot_index][fog_index].empty()):
                    while not self.Queue_fog_comp[iot_index][fog_index].empty():
                        get_task = self.Queue_fog_comp[iot_index][fog_index].get()
                        if self.time_count - get_task['time'] + 1 <= self.max_delay:
                            self.task_on_process_fog[iot_index][fog_index]['size'] \
                                = get_task['size']
                            self.task_on_process_fog[iot_index][fog_index]['time'] \
                                = get_task['time']
                            self.task_on_process_fog[iot_index][fog_index]['remain'] \
                                = self.task_on_process_fog[iot_index][fog_index]['size']
                            break
                        else:
                            self.process_delay[get_task['time'], iot_index] = self.max_delay
                            self.process_delay_unfinish_ind[get_task['time'], iot_index] = 1

                # PROCESS
                # Fog节点处理任务
                self.fog_drop[iot_index, fog_index] = 0
                if self.task_on_process_fog[iot_index][fog_index]['remain'] > 0:
                    # 计算能力被连接到该Fog的所有IoT设备共享
                    self.task_on_process_fog[iot_index][fog_index]['remain'] = \
                        self.task_on_process_fog[iot_index][fog_index]['remain'] \
                        - self.comp_cap_fog[fog_index] / iot_comp_density / self.fog_iot_m[fog_index]
                    # if no remain, compute processing delay
                    if self.task_on_process_fog[iot_index][fog_index]['remain'] <= 0:
                        self.process_delay[self.task_on_process_fog[iot_index][fog_index]['time'],iot_index] \
                            = self.time_count - self.task_on_process_fog[iot_index][fog_index]['time'] + 1
                        self.task_on_process_fog[iot_index][fog_index]['remain'] = np.nan
                    elif self.time_count - self.task_on_process_fog[iot_index][fog_index]['time'] + 1 == self.max_delay:
                        self.process_delay[self.task_on_process_fog[iot_index][fog_index]['time'], iot_index] = \
                            self.max_delay
                        self.process_delay_unfinish_ind[self.task_on_process_fog[iot_index][fog_index]['time'],
                                                        iot_index] = 1
                        self.fog_drop[iot_index, fog_index] = self.task_on_process_fog[iot_index][fog_index]['remain']
                        self.task_on_process_fog[iot_index][fog_index]['remain'] = np.nan

                        self.drop_fog_count = self.drop_fog_count + 1

                # OTHER INFO
                # 更新Fog积压任务量（用于状态观测）
                if self.fog_iot_m[fog_index] != 0:
                    self.b_fog_comp[iot_index, fog_index] \
                        = np.max([self.b_fog_comp[iot_index, fog_index]
                                  - self.comp_cap_fog[fog_index] / iot_comp_density / self.fog_iot_m[fog_index]
                                  - self.fog_drop[iot_index, fog_index], 0])

        # TRANSMISSION QUEUE UPDATE ===================
        # 更新传输队列
        for iot_index in range(self.n_iot):

            iot_tran_cap = np.squeeze(self.tran_cap_iot[iot_index,:])
            iot_bitarrive = np.squeeze(self.bitArrive[self.time_count, iot_index])

            # INPUT
            # 如果动作是卸载到Fog，将任务加入传输队列
            if iot_action_local[iot_index] == 0:
                tmp_dict = {'size': self.bitArrive[self.time_count, iot_index], 'time': self.time_count,
                            'fog': iot_action_fog[iot_index]}
                self.Queue_iot_tran[iot_index].put(tmp_dict)

            # TASK ON PROCESS
            # 如果当前没有任务在传输，且队列不为空，取出一个任务开始传输
            if math.isnan(self.task_on_transmit_local[iot_index]['remain']) \
                    and (not self.Queue_iot_tran[iot_index].empty()):
                while not self.Queue_iot_tran[iot_index].empty():
                    get_task = self.Queue_iot_tran[iot_index].get()
                    if get_task['size'] != 0:
                        if self.time_count - get_task['time'] + 1 <= self.max_delay:
                            self.task_on_transmit_local[iot_index]['size'] = get_task['size']
                            self.task_on_transmit_local[iot_index]['time'] = get_task['time']
                            self.task_on_transmit_local[iot_index]['fog'] = int(get_task['fog'])
                            self.task_on_transmit_local[iot_index]['remain'] = \
                                self.task_on_transmit_local[iot_index]['size']
                            break
                        else:
                            self.process_delay[get_task['time'], iot_index] = self.max_delay
                            self.process_delay_unfinish_ind[get_task['time'], iot_index] = 1

            # PROCESS
            # 传输任务
            if self.task_on_transmit_local[iot_index]['remain'] > 0:
                self.task_on_transmit_local[iot_index]['remain'] = \
                    self.task_on_transmit_local[iot_index]['remain'] \
                    - iot_tran_cap[self.task_on_transmit_local[iot_index]['fog']]

                # UPDATE FOG QUEUE
                # 传输完成，将任务加入对应的Fog计算队列
                if self.task_on_transmit_local[iot_index]['remain'] <= 0:
                    tmp_dict = {'size': self.task_on_transmit_local[iot_index]['size'],
                                'time': self.task_on_transmit_local[iot_index]['time']}
                    self.Queue_fog_comp[iot_index][self.task_on_transmit_local[iot_index]['fog']].put(tmp_dict)

                    # OTHER INFO
                    fog_index = self.task_on_transmit_local[iot_index]['fog']
                    self.b_fog_comp[iot_index, fog_index] \
                        = self.b_fog_comp[iot_index, fog_index] + self.task_on_transmit_local[iot_index]['size']
                    self.process_delay_trans[self.task_on_transmit_local[iot_index]['time'], iot_index] \
                        = self.time_count - self.task_on_transmit_local[iot_index]['time'] + 1
                    self.task_on_transmit_local[iot_index]['remain'] = np.nan

                elif self.time_count - self.task_on_transmit_local[iot_index]['time'] + 1 == self.max_delay:
                     self.process_delay[self.task_on_transmit_local[iot_index]['time'], iot_index] = self.max_delay
                     self.process_delay_trans[self.task_on_transmit_local[iot_index]['time'], iot_index] \
                        = self.max_delay
                     self.process_delay_unfinish_ind[self.task_on_transmit_local[iot_index]['time'], iot_index] = 1
                     self.task_on_transmit_local[iot_index]['remain'] = np.nan

                self.drop_trans_count = self.drop_trans_count + 1

            # OTHER INFO
            # 更新预计传输完成时间（用于状态观测）
            if iot_bitarrive != 0:
                tmp_tilde_t_iot_tran = np.max([self.t_iot_tran[iot_index] + 1, self.time_count])
                self.t_iot_comp[iot_index] = np.min([tmp_tilde_t_iot_tran
                                                    + math.ceil(iot_bitarrive * (1 - iot_action_local[iot_index])
                                                     / iot_tran_cap[iot_action_fog[iot_index]]) - 1,
                                                    self.time_count + self.max_delay - 1])

        # COMPUTE CONGESTION (FOR NEXT TIME SLOT)
        # 计算拥塞情况（用于下一个时间步）
        self.fog_iot_m_observe = self.fog_iot_m
        self.fog_iot_m = np.zeros(self.n_fog)
        for fog_index in range(self.n_fog):
            for iot_index in range(self.n_iot):
                if (not self.Queue_fog_comp[iot_index][fog_index].empty()) \
                        or self.task_on_process_fog[iot_index][fog_index]['remain'] > 0:
                    self.fog_iot_m[fog_index] += 1

        # TIME UPDATE
        # 更新时间步
        self.time_count = self.time_count + 1
        done = False
        if self.time_count >= self.n_time:
            done = True
            # set all the tasks' processing delay and unfinished indicator
            # 游戏结束，设置所有未完成任务的延迟和标志
            for time_index in range(self.n_time):
                for iot_index in range(self.n_iot):
                    if self.process_delay[time_index, iot_index] == 0 and self.bitArrive[time_index, iot_index] != 0:
                        self.process_delay[time_index, iot_index] = (self.time_count - 1) - time_index + 1
                        self.process_delay_unfinish_ind[time_index, iot_index] = 1

        # OBSERVATION
        # 生成新的观测状态
        observation_all_ = np.zeros([self.n_iot, self.n_features])
        lstm_state_all_ = np.zeros([self.n_iot, self.n_lstm_state])
        if not done:
            for iot_index in range(self.n_iot):
                # observation is zero if there is no task arrival
                if self.bitArrive[self.time_count, iot_index] != 0:
                    # state [A, B^{comp}, B^{tran}, [B^{fog}]]
                    observation_all_[iot_index, :] = np.hstack([
                        self.bitArrive[self.time_count, iot_index],
                        self.t_iot_comp[iot_index] - self.time_count + 1,
                        self.t_iot_tran[iot_index] - self.time_count + 1,
                        self.b_fog_comp[iot_index, :]])

                lstm_state_all_[iot_index, :] = np.hstack(self.fog_iot_m_observe)

        return observation_all_, lstm_state_all_, done