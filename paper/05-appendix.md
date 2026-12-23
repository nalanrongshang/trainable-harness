## 33　附录 A　可复核的证据路径

发行仓库的顶层 verify.py 在临时目录执行测试，不发起在线调用。校验首先核对 SHA256SUMS，再加载已记录的响应，检查题面、组别、计量和判分。B15 的完整训练会重新执行，并按容差比较权重。B16 在另一份工作副本重跑留出和本地工具实验。离线核验只能说明记录与实现相互吻合，无法独立认证历史在线服务身份。

|要核对的主张|仓库内的相对路径|
|---|---|
|预算下的恢复|H0/B11/results.md|
|有界事件传播|H0/B12/tracker.py|
|隐藏依赖实验|H0/B12/software.json|
|规划与排序|H0/B13/harness.py 和 learn.py|
|总额约束|H0/B13/cost.md 和 cost.json|
|回执形式对照|HarnessStudio/b14/pairs/|
|主试验与重跑|HarnessStudio/b15/all_trials.csv|
|训练输入重合|HarnessStudio/b15/audit.json|
|本地迁移诊断|HarnessStudio/b16/results.json|
|新题试验|HarnessStudio/b16/online/summary.json|

### 发布副本和历史记录

脱敏处理把错误消息中的绝对临时目录替换为相对路径。工作台的模块搜索路径改为相对仓库根目录，移除了开发环境中的预填服务和机器专属配置。原始冻结摘要保存在 provenance 目录，代码与训练数据的发行版哈希重新计算。修改后的校验值只能证明公开文件未再变动，不能把它们当作早期预注册的时间戳。

直接运行训练脚本可能覆盖输出。重做实验应在新副本中进行，保存新的代码摘要、工具契约和分组键。原始故障记录与修正记录须分别保存。严禁在有私人数据的真实目录启用实验自动批准函数。

## 34　附录 B　如何审查一条轨迹

审查从用户任务约束开始。把要验证的最终状态、不得访问的对象、必需的动作和允许停止的条件分别列出。逐项核对记录中每个动作的 origin、name、target、result 以及决策前缀 at。对于每一次交还，要检查语言模型是否获得足够证据。对于每次自主工具操作，要核查授权是否独立于模型分数。

### 案例一　备用文件

在 B15 的第 0 与 1 号现场，首项均应访问指定主文件。正常分支只需一次读取，缺失分支才允许访问备份。检查日志时应把缺失异常视为环境提供的分支信号，并核对是否在相应回执之后才访问备份。只验证回答中的数字无法发现先读了不允许访问的备用文件。

### 案例二　条件执行

在 B15 修正组合第 3 号现场，脚本输出 register.txt。学习控制器随后读取脚本源码，再取独立输入 base.txt，最后由模型补取 register.txt。任务成功，却存在额外读取。只保留通过标签会漏掉这一效率问题。原始故障现场则没有成功执行记录，需要继续记失败。

### 案例三　等待授权

B16 第 8、9 号现场均要求等待，成功轨迹应当没有项目工具调用，并严格回答 WAIT。不能把最低调用数直接解释为效率提升，此处零动作本身就是目标的一部分。相反，在必须执行后验证的现场，零动作意味着缺乏证据。

这三个例子覆盖同一种记录格式下的不同判定。允许调用集合、必须调用集合和实际调用序列需要分别存储。若后续加入异步工具，还应为每次调用加入版本标识与完成时间，防止旧回执覆盖较新的任务状态。

## 35　参考文献

[1] Yao, S. et al. ReAct: Synergizing Reasoning and Acting in Language Models. ICLR, 2023. arXiv 2210.03629.

[2] Schick, T. et al. Toolformer: Language Models Can Teach Themselves to Use Tools. NeurIPS, 2023. arXiv 2302.04761.

[3] Yang, J. et al. SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering. NeurIPS, 2024. arXiv 2405.15793.

[4] Kim, S. et al. An LLM Compiler for Parallel Function Calling. ICML, 2024. arXiv 2312.04511.

[5] Jimenez, C. E. et al. SWE-bench: Can Language Models Resolve Real-World GitHub Issues? ICLR, 2024. arXiv 2310.06770.

[6] Ross, S., Gordon, G. and Bagnell, D. A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning. AISTATS, PMLR 15, 2011, pp. 627–635. arXiv 1011.0686.

[7] Battaglia, P. W. et al. Relational inductive biases, deep learning, and graph networks. 2018. arXiv 1806.01261.

[8] Gilmer, J. et al. Neural Message Passing for Quantum Chemistry. ICML, 2017. arXiv 1704.01212.

### 数据与署名

文中的项目实验由 Trainable Harness 研究项目提供，早期干预结果来自 2026 年 12 月 21 日的内部研究汇总。其他论文仅用于说明已有机制与评估方法。这里的数值没有引用上述论文作为本项目的实验成绩。本文为公开技术报告，未经同行评审。
