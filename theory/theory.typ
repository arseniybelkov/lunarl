=== Notation:
- $tau = (a_0, a_1, ..., a_T)$ - a set of actions taken by an agent during an episode.
- $R(tau) = sum_t r_t$ - rewards received by an agent for each action.
- $pi_theta (a|s)$ - policy. Distribution over a set of actions.
= Vanilla Gradient Policy

We want to maximize total reward $J(pi_theta) =  "E"_(tau ~ pi_theta (a|s)) [R(tau)]$ w.r.t. agent parameters $bold(theta)$.


$ nabla_theta J(pi_theta) = nabla_theta "E"_tau [R(tau)] = nabla_theta integral_tau R(tau) P(tau|theta) =??? integral_tau R(tau) nabla_theta P(tau|theta) $
$ (*) space nabla_theta P(tau|theta) = P(tau|theta) nabla_theta log P(tau|theta) $
$ "Let's use" (*) => nabla_theta J(pi_theta) = integral_tau R(tau) P(tau|theta) nabla_theta log P(tau|theta) = "E"_tau [R(tau) nabla_theta log P(tau|theta)] $
$ (**) space nabla_theta log P(tau|theta) = nabla_theta log [P(s_0) product_(t) {P(s_(t+1)|s_t, a_t) pi_theta (a_t|s_t)}] = space \ = nabla_theta log P(s_0) + nabla_theta sum_t log [P(s_(t+1)|s_t,a_t) pi_theta (a_t|s_t)] = 0 + sum_t nabla_theta log [P(s_(t+1)|s_t,a_t) + nabla_theta sum_t log pi_theta (a_t|s_t) = \ = 0 + sum_t 0 + nabla_theta sum_t log pi_theta (a_t|s_t) = nabla_theta sum_t log pi_theta (a_t|s_t) $
$ "Let's use" (**) "in" nabla_theta J(pi_theta) => nabla_theta J(pi_theta) = "E"_tau [R(tau) nabla_theta sum_t log pi_theta (a_t|s_t)] $
We can substitute $"E"_tau$ with mean for 'implementation' purposes:

$nabla_theta J(pi_theta) approx 1/N sum_(tau in [tau_0, tau_1, ..., tau_(N-1)]) [R(tau) nabla_theta sum_t log pi_theta (a_t|s_t)]$