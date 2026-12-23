# OPAL: a reactive optimizer
<p align="center"><b>A PyTorch optimizer wrapper that lets a coding agent change the optimizer while your model trains.</b></p>
<p align="center">
<a href="https://xingjianbai.com/reactive-optimizers/">Blog post</a> �
<a href="https://arxiv.org/abs/2610.33826">Paper</a> �
<a href="https://www.alphaxiv.org/abs/2610.33826">alphaXiv</a> �
<a href="https://github.com/xingjian-bai/opal/blob/main/docs/GUIDE.md">Guide</a> �
<a href="#start-with-your-coding-agent">Start with your agent</a> �
<a href="https://github.com/xingjian-bai/opal/blob/main/examples/README.md">Examples</a>
</p>
Most networks are trained with an optimizer that is fixed before training starts. OPAL (OPtimizer with an Agent in
the Loop) turns the optimizer into a program that an agent keeps rewriting during the run. You wrap your PyTorch
optimizer in one line. Every so often the agent (Claude Code) reads what the run reports and decides whether to
rewrite two small programs: the optimizer program, which turns gradients into updates at every step, and an analysis
program, which measures whatever the agent wants to look at.
The agent can change anything that can be written as optimizer code: the update rule of each parameter group, the
