# Optimizing an RL Pendulum-Balancing Policy for Memory Footprint

## 1. Introduction

Balancing an inverted pendulum is a classic benchmark for control and reinforcement learning (RL). It is a fast, unstable, nonlinear system: a small error grows quickly, so the controller must react in real time. In this project we study how **small** such a learned controller can be made. A policy that fits in very little memory can run on a cheap microcontroller instead of a full computer.

### 1.1 The plant: a cheap Furuta pendulum

The system is a **Furuta pendulum**, also called a rotary inverted pendulum. The system is underactuated: there are two degrees of freedom but only one input.

We call the build *cheap* on purpose. The arm is driven by an open-loop **NEMA-17 stepper motor (17HS4401)**, not by a servo with an encoder-based torque loop. Such a motor is inexpensive, but it has limits: finite holding torque, back-EMF at speed, cogging, and the risk of **stalling** (losing synchronization) when the arm is pushed too hard. These effects matter for the controller, so they are part of the model.

The planned deployment is a two-board setup. A **Raspberry Pi 5** runs the high-level control and the learned policy, and an **STM32** microcontroller handles the real-time motor and sensor side. The two communicate over SPI.

<!-- TODO: insert photo / screenshot of the pendulum and the MuJoCo simulation here -->
> **[Figure 1 – placeholder]** Screenshot of the Furuta pendulum: real hardware and MuJoCo model.

### 1.2 Digital twin

The plant is modelled in **MuJoCo**, together with an electromechanical model of the stepper motor (holding torque, back-EMF, microstepping, cogging, stall). A **Gymnasium** environment, `FurutaPendulum-v0`, wraps the simulation. The agent observes the pendulum angle (as $\sin\theta$ and $\cos\theta$), its angular velocity, and the arm angle and velocity. It outputs a target arm velocity at 50 Hz, while the physics and the motor model run at 2000 Hz. An episode ends early if the motor stalls or if the arm turns more than one full turn in either direction.

### 1.3 Reward function

The reward is bounded in $[0, 1]$ and is $0$ when the stepper stalls or the arm limit is hit. Otherwise it combines an upright term with two damping terms:

$$
r = 0.05\,f_{\mathrm{up}} + 0.95\,f_{\mathrm{up}}\,d_{\mathrm{vel}}\,d_{\mathrm{arm}}
$$

$$
f_{\mathrm{up}} = \left(\tfrac{1 - \cos\theta}{2}\right)^2, \qquad
d_{\mathrm{vel}} = e^{-0.3\,\dot\theta^2}, \qquad
d_{\mathrm{arm}} = e^{-0.05\,\phi^2 - 0.005\,\dot\phi^2 - 0.002\,u^2}
$$

Here $\theta = \pi$ is the upright position, $\phi$ is the arm angle and $u$ is the commanded arm velocity. The term $f_{\mathrm{up}}$ rewards being upright. Only a small share (5%) is given for just passing through the top. Most of the reward (95%) needs the pendulum to be upright, nearly still ($d_{\mathrm{vel}}$), and the arm to be near the centre and moving smoothly ($d_{\mathrm{arm}}$). This stops the agent from spinning through the top like a windmill, and forces it to brake and balance.

### 1.4 Learning method

The baseline controller is trained with **Proximal Policy Optimization (PPO)** from `stable-baselines3`, using an MLP actor-critic policy. Training uses a hybrid reset: half of the episodes start near the upright position, and half start from a random angle so the agent also learns the full swing-up. The result is a full-size reference agent. All smaller policies are compared against it.

### 1.5 Optimization

The main part of this report is the search for compact policies. An optimization framework explores network architectures and looks for the best trade-off between balancing reward and memory footprint. This is covered in the following sections.

## 2. Evolutionary optimization of memory footprint and success metrics

The goal is to reduce the memory footprint of a PPO-trained policy while keeping its ability to balance the digital twin. Each trained actor is pruned layer by layer (L1 unstructured pruning, sparsity 0–95% per layer, step 5%) without retraining. Optuna searches the per-layer sparsities as a multi-objective problem, and every candidate is evaluated deterministically on the same 8 start states. The memory footprint counts only the non-zero actor weights and biases (float32) as the ones that are 0 value are conisdered pruned completly and prefore can be removed.

To see the pareto graphs and points interactively we provide the `optuna_studies.db` database in the repository with all the experiments. To run it locally `uvx optuna-dashboard sqlite:///experiments/optuna_studies.db`
<img src="/docs/images/db.png" alt="figure showing the optuna study previewer" width="80%"/>

| # | Run | Actor | Objectives |
|---|-----|-------|------------|
| 1 | `memory_optimization_64` | 3 × 64 | reward, memory |
| 2 | `memory_optimization_128` | 3 × 128, updated reward | reward, memory |
| 3 | `choosen_precise_metrics_64_4obj_nsga` | 3 × 64 (baseline of run 1) | control metrics, memory |
| 4 | `choosen_precise_metrics_128_4obj_nsga` | 3 × 128 (baseline of run 2) | control metrics, memory |
| 5 | `deep_model_optimization` | 5 × 128 | reward, memory |
| 6 | `deep_model_optimization_precise_metrics_3obj_nsga3` | 5 × 128 (baseline of run 5) | return, RMSE, memory |

Runs 1, 2 and 5 maximize the mean episode reward. Runs 3, 4 and 6 replace the reward with chosen control metrics, such as angle RMSE, control effort and time spent upright.

### 2.1 Results

**Run 1 – `memory_optimization_64`.** The baseline uses 18 KB with a mean reward of 580. The best sample uses 10.64 KB with a mean reward of 892. Pruning therefore improved the policy and reduced its memory at the same time, without retraining. The pruned policy also balances visibly more stably. The search took about 1 min, while retraining takes about 15 min.

### Pareto graph
*X axis* - Reward.

*Y axis* - Memory footprint (kB).

As a help to interpretation, the ideal sample should be in bottowm right corner as to maximize the reward and minimize the footprint.

![pareto graph](/docs/images/memory_optimization_64/pareto_64.png)

### Optimization history graph
showing the sampling progress

![history graph](/docs/images/memory_optimization_64/history.png)

### Hyperparameter importance

The distinguishable difrence in importance of memory footprint hapens in the middle layer of netowrk 

![importance graph](/docs/images/memory_optimization_64/importance.png)

**Run 2 – `memory_optimization_128`.** With the updated reward, the baseline is already stable, and no pruned policy exceeds it. Pruning instead trades a small loss in reward for a large memory reduction. The baseline uses 68 KB with a mean reward of 944. A representative Pareto point uses 29.4 KB with a mean reward of 934, so memory drops by 57% for a 1% loss in reward.

### Pareto graph
*X axis* - Reward.

*Y axis* - Memory footprint (kB).

As a help to interpretation, the ideal sample should be in bottowm right corner as to maximize the reward and minimize the footprint.

![pareto graph](/docs/images/memory_optimization_128/pareto.png)

### Optimization history graph
showing the sampling progress

![history graph](/docs/images/memory_optimization_128/history.png)

### Optimization history graph
showing the sampling progress

![importance graph](/docs/images/memory_optimization_128/importance.png)

### Hyperparameter importance

Simillarly to the previous run, the distinguishable difrence in importance of memory footprint hapens in the middle layer of netowrk 

**Run 3 – chosen metrics, 3 × 64.** The results are similar to run 1.

### Pareto graph 1
*X axis* - Whole-Episode RMSE (rad).

*Y axis* - Memory footprint (kB).

As a help to interpretation, the ideal sample should be in bottowm left corner as to minimize the RMSE and minimize the footprint.

![pareto graph](/docs/images/choosen_precise_metrics_64/pareto_rmse.png)

### Pareto graph 2
*X axis* - Time Spent Upright (%).

*Y axis* - Memory footprint (kB).

As a help to interpretation, the ideal sample should be in bottowm right corner as to maximize the Time spent Upright and minimize the footprint.

![pareto graph](/docs/images/choosen_precise_metrics_64/pareto_TSU.png)


### Optimization history graph
showing the sampling progress of the RMSE and TSU

![history graph](/docs/images/choosen_precise_metrics_64/history_rmse.png)

![history graph](/docs/images/choosen_precise_metrics_64/history_TSU.png)

### Hyperparameter importance

Simillarly to the run 1 and run 2, the distinguishable difrence in importance of memory footprint hapens in the middle layer of netowrk 


![importance graph](/docs/images/choosen_precise_metrics_64/importance.png)

**Run 4 – chosen metrics, 3 × 128.** The results are similar to run 2.

### Pareto graph 1
*X axis* - Whole-Episode RMSE (rad).

*Y axis* - Memory footprint (kB).

As a help to interpretation, the ideal sample should be in bottowm left corner as to minimize the RMSE and minimize the footprint.

![pareto graph](/docs/images/choosen_precise_metrics_128/pareto_rmse.png)

### Pareto graph 2
*X axis* - Time Spent Upright (%).

*Y axis* - Memory footprint (kB).

As a help to interpretation, the ideal sample should be in bottowm right corner as to maximize the Time spent Upright and minimize the footprint.

![pareto graph](/docs/images/choosen_precise_metrics_128/pareto_TSU.png)


### Optimization history graph
showing the sampling progress of the RMSE and TSU

![history graph](/docs/images/choosen_precise_metrics_128/history_TSU.png)

![history graph](/docs/images/choosen_precise_metrics_128/history_rmse.png)

### Hyperparameter importance

The same as in the run 1, run 2 and run 3, the distinguishable difrence in importance of memory footprint hapens in the middle layer of netowrk 

![importance graph](/docs/images/choosen_precise_metrics_128/importance.png)


**Run 5 – `deep_model_optimization`.** The deep baseline is a weak controller: it uses 261.5 KB with a mean reward of 190.9. Light pruning slightly improves it, reaching a reward of 192.8 at 6% sparsity (245.3 KB). The reward stays at the baseline level up to 16% sparsity (219.9 KB, reward 190.3). Beyond about 50% sparsity the reward drops below 25.

![pareto graph](/docs/images/deep_model_optimization/pareto.png)

![history graph](/docs/images/deep_model_optimization/history.png)

![importance graph](/docs/images/deep_model_optimization/importance.png)




**Run 6 – chosen metrics, 5 × 128.** The first attempt (4 objectives, feasibility threshold of 20% time upright) produced no feasible trial, because the baseline itself is upright only 0.4% of the time. That run is therefore not significant. The repeated run uses three objectives (return, whole-episode angle RMSE, memory) and a constraint relative to the baseline: a feasible policy must keep at least 50% of the baseline return. NSGA-III ran 600 trials (population 40, 15 generations). The best pruned policy keeps 89% of the baseline return (169.6) at 16% sparsity (219.5 KB), with an RMSE of 1.482 rad against 1.422 rad for the baseline. The smallest feasible policy keeps 55% of the return at 28% sparsity (187.5 KB).



### 2.3 Conclusions

<!-- Figure / table: memory reduction vs. performance change across runs 1–6 -->
