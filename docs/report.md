# Optimizing an RL Pendulum-Balancing Policy for Memory Footprint

## 1. Introduction

Balancing an inverted pendulum is a classic benchmark for control and reinforcement learning (RL). It is a fast, unstable, nonlinear system: a small error grows quickly, so the controller must react in real time. In this project we study how **small** such a learned controller can be made. A policy that fits in very little memory can run on a cheap microcontroller instead of a full computer.

The project therefore has two goals:

1. Train an RL agent that swings the pendulum up and balances it upright in a digital twin.
2. Find the best trade-off between balancing performance and the policy's memory footprint, using the full-size agent as the baseline.

### 1.1 The plant: a cheap Furuta pendulum

The system is a **Furuta pendulum**, also called a rotary inverted pendulum. A horizontal arm rotates in the horizontal plane and carries a pendulum rod at its tip. The rod swings freely in a vertical plane. Only the arm is actuated, so the controller must move the arm to swing the rod up and then hold it upright. The system is underactuated: there are two degrees of freedom but only one input.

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
