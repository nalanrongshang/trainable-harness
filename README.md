# Trainable Harness

**可独立训练的智能体执行控制器 · Research preview · MIT**

在语言模型的两次请求之间，哪些工作可以由一个小型控制器完成？这个仓库提供结构化任务图、可复核的工具回执、独立评分网络、普通模型循环和强规则对照，以及能在本地启动的 Harness Studio。

[37 页中文论文](paper/trainable-harness.pdf) · [研究路线](paper/01-foundations.md) · [复现说明](REPRODUCING.md) · [安全边界](SECURITY.md) · [MIT](LICENSE)

## 先看一次工具决策

在装有 Python 3.12 或 3.14 的终端进入仓库。B13 演示仅需标准库，自动创建示例并验证打包结果，预期输出包含 1260。无需 GPU、密钥或在线模型。

~~~shell
python -X utf8 H0/B13/demo.py
~~~

安装轻量复核依赖并检查已保存的实验。建议在独立虚拟环境中执行。

~~~shell
python -m pip install -r requirements.txt
python -X utf8 verify.py
~~~

启动工作台。Windows 可使用附带的启动脚本。其他环境请先查看系统依赖和限制。

~~~shell
python -X utf8 HarnessStudio/studio.py
~~~

使用自有服务或本机 CC Switch。仓库未附第三方大模型权重。工作台提供项目工具、附件、模型选择和可选联网，详见 [工作台说明](HarnessStudio/使用说明.md)。B15、B16 的自动派发只在隔离实验运行，日常工作台保持逐项授权。

## 目前观察到了什么

|新题在线实验|成功|模型请求|工具操作|报告 Token|累计秒|
|---|---:|---:|---:|---:|---:|
|同模型普通循环|10/10|31|26|738,440|84.926|
|学习控制器与保守过滤|10/10|21|26|500,420|60.669|
|强化规则与保守过滤|10/10|21|25|499,612|53.433|

所有项目由代码生成，工具和模型实际调用。B16 请求减少 32.26%，强规则也只用 21 次。B15 的 14 个现场请求减少 62.50%，但全部评分输入在训练中出现过。未经限制的策略在八道定向限制题中有七次选错动作。当前证据支持继续研究本地执行控制，尚未证明超越强规则或商业产品。没有把报告 Token 折算成账单。

## 导航

|位置|用途|
|---|---|
|[H0/main](H0/main) 和 [H0/local](H0/local)|早期动作、状态与预算实验源码|
|[B03](H0/B03) 至 [B10](H0/B10)|协作任务、回执恢复、多输入工作流、成本控制和历史实验|
|[B11](H0/B11)|未确认产物和核验预算|
|[B12](H0/B12)|事件驱动的证据更新与隐藏依赖反例|
|[B13](H0/B13)|可直接运行的工具图规划、训练、小模型和验证|
|[B14](HarnessStudio/b14/实验报告.md)|真实模型与工具回执格式实验|
|[B15](HarnessStudio/b15/实验报告.md)|主试验、规则反例、故障补测和留出审计|
|[B16](HarnessStudio/b16/实验报告.md)|关系表示、保守控制与新题对照|
|[paper](paper)|论文、可编辑源文和排版程序|
|[provenance](provenance)|原实验冻结文件的摘要与发布处理说明|

## 参与研究

优先欢迎能区分策略的独立任务、失败样例、跨平台复现和强规则对照。请阅读 [贡献说明](CONTRIBUTING.md)。项目只包含可公开的研究实现和合成证据。个人历史、服务凭据、原始私有数据、第三方运行时、重复压缩包与大型训练中间快照不在仓库内。

**English overview.** Trainable Harness studies when a small, separately trained policy can execute tools, check evidence or return control to an LLM. Start with the offline demo and verification commands above. The experiments use synthetic projects and real tool receipts. Request savings over a direct loop do not establish superiority over strong rules. The research policies are isolated from the default desktop application.
