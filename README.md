# POS RL Blockchain Simulator

本项目包含一个 Flask 后端与一个简单的前端页面（web/index.html），用于实时模拟基于强化学习（RL）与传统 PoS 的区块提议流程，并对能耗、去中心化与安全等指标进行对比展示。

## 运行环境
- Python 3.9+
- 建议使用虚拟环境（venv 或 conda）

## 安装依赖
本项目未附带 requirements.txt，以下为运行服务端和基础流水线所需的核心依赖（按代码导入统计）：
- Flask
- pandas
- numpy
- gymnasium（如果只运行服务端和前端展示，不强制）
- scikit-learn（full_pipeline 预处理使用）
- scipy（统计函数在数据处理脚本中使用）
- torch（如需训练/加载 RL 模型时使用）
- seaborn、matplotlib（可视化脚本中使用，非必须）

最小可运行后端建议安装：
```
pip install flask pandas numpy scikit-learn
```
如果你希望运行/复现实验脚本或训练：
```
pip install gymnasium seaborn matplotlib scipy torch
```

## 启动后端服务
在项目根目录下执行（自动寻找可用端口，从 5000 起）：
```
python3 app.py
```
启动成功会输出类似：
```
Serving on http://localhost:5002/
 * Running on http://127.0.0.1:5002
```

## 访问前端页面
浏览器打开：
```
http://127.0.0.1:5002/
```
该页面提供参数面板，可调整：
- steps：仿真步数（前端默认 200）
- candidate_cap：候选集上限（0 表示不限制）
- 能耗模型参数：cpu_watts_active、memory_j_per_mb、net_j_per_mb、storage_j_per_mb、peers、per_candidate_bytes、alpha_size、beta_gas_overhead、peer_scale_k

点击 Start 后，前端通过 SSE 连接 /stream，将参数传递到后端并开始实时接收区块与指标。

## 后端 API
- GET `/`：返回前端页面 web/index.html
- GET `/stream`：SSE 实时流
  - 可选查询参数：
    - steps（int，默认 200）
    - model（str，默认 ppo_validator_selection.zip）
    - candidate_cap（int，默认 0）
    - cpu_watts_active、memory_j_per_mb、net_j_per_mb、storage_j_per_mb、peers、per_candidate_bytes、alpha_size、beta_gas_overhead、peer_scale_k（均为可选，详见 app.py）
- GET `/healthz`：健康检查与运行指标
  - 返回缓存命中率、请求时延均值、SSE 初始化耗时均值、最近错误、最近一次 tick 指标等。

## 数据文件
- largeData.csv：示例数据文件，后端默认从该文件加载并缓存。
- ppo_validator_selection.zip：默认 RL 模型路径（如需）。

## 常见问题
1) 端口被占用
- app.py 会自动寻找可用端口（5000 起），注意控制台输出的实际端口。

2) 加载数据或 SSE 报错
- 查看 `/healthz` 返回的 errors 字段（仅保留最近若干条）。
- 控制台也会打印 Serving on 与错误堆栈信息，便于排查。

3) 依赖问题
- 如果仅需运行服务端和前端展示，按“最小可运行后端建议安装”安装即可。
- 若需要复现实验训练或更多分析脚本，再安装扩展依赖。