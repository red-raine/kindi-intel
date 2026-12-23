[![OPAL: a reactive optimizer](https://github.com/xingjian-bai/opal)]

A PyTorch optimizer wrapper that lets a coding agent change the optimizer while your model trains.

- Blog post: https://xingjianbai.com/reactive-optimizers/
- Paper: https://arxiv.org/abs/2610.33826
- alphaXiv: https://www.alphaxiv.org/abs/2610.33826
- Guide: https://github.com/xingjian-bai/opal/blob/main/docs/GUIDE.md
- Start with your coding agent: see the repo section `#start-with-your-coding-agent`
- Examples: https://github.com/xingjian-bai/opal/blob/main/examples/README.md

Most networks are trained with an optimizer that is fixed before training starts. OPAL (OPtimizer with an Agent in the Loop) turns the optimizer into a program that an agent keeps rewriting during the run. You wrap your PyTorch optimizer in one line. Every so often the agent (Claude Code) reads what the run reports and decides whether to rewrite two small programs: the optimizer program, which turns gradients into updates at every step, and an analysis program, which measures whatever the agent wants to look at.

The agent can change anything that can be written as optimizer code: the update rule of each parameter group, the learning rates and their schedules, momentum and β₂, preconditioning, clipping, guards against loss spikes. It is asked not to touch your model, data, loss, batch size, number of steps or evaluation. Its programs run inside your training process, so this is a rule, not a sandbox (see Safety). Until the agent changes something, the wrapped run is bit-for-bit the same as the plain one.
