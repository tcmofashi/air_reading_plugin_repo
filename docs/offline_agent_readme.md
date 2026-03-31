# Air-Reading Offline Agent README

这份文档是给 AI agent 看的。`offline` 的职责只有两个：

1. 检查本机环境和配置是否足以支撑线上自动链路
2. 对“自动训练 -> 自动部署 -> 在线推理”做一次离线 smoke

它不是日常维护入口。手工 `batch`、`cycle`、`promote` 不应该成为常态工作流；线上真实维护应由主程序自动完成。

## 对齐原则

- offline smoke 必须复用完整原始 `reply prompt`，不能改成摘要版
- offline smoke 必须复用同一个 `AirReadingOnlineClient`
- offline 自动化 smoke 必须复用真实 `run_air_reading_cycle`
- offline 部署必须复用同一个 `current_adapter_path.txt`、同一个 `merge -> serving_model_output_path -> restart_vllm`
- 默认应由插件自己托管 vLLM；不要依赖手工预启动或复用外部旧服务
- offline config 不应该复制线上 secrets；若未提供 `[teacher_generation]`，代码会自动回退到主配置里的 teacher 设置

## 入口

- 配置模板：[offline_agent_config.template.toml](/home/tcmofashi/chatbot/MaiBot/plugins/air_reading_plugin/offline/offline_agent_config.template.toml)
- 本机实际配置：[offline_agent_config.local.toml](/home/tcmofashi/chatbot/MaiBot/plugins/air_reading_plugin/offline/offline_agent_config.local.toml)
- 统一入口：[run_offline_agent.py](/home/tcmofashi/chatbot/MaiBot/plugins/air_reading_plugin/offline/run_offline_agent.py)

推荐直接使用：

```bash
python -m plugins.air_reading_plugin.offline.run_offline_agent \
  --config-path plugins/air_reading_plugin/offline/offline_agent_config.local.toml \
  --mode automation-smoke
```

这个入口会按配置执行：

1. 可选先停 vLLM，释放资源并验证重启链路
2. 运行一次真实自动化 cycle smoke
   固定复用 `run_air_reading_cycle`
   固定使用 `--skip-report`
   不做手工 promote
3. 可选重启 vLLM
4. 使用同一个在线推理栈做小样本 smoke

## 可用模式

- `automation-smoke`
  跑一次自动训练/部署链路冒烟，再用真实在线栈做 smoke。
- `restart-vllm`
  用线上同一脚本起服务。
- `stop-vllm`
  停线上同一服务。
- `smoke`
  从最新 reply log 抽一条完整 prompt，调用本地 vLLM 做一次真实约束生成。

offline 不再暴露 `batch`、`cycle`、`promote` 这类手工维护模式。

## 机器相关的主要调参位

这些字段是 agent 最常需要按本机环境改的。

- 环境与显存：
  - `[training_pipeline].cuda_visible_devices`
  - `[managed_vllm].cuda_visible_devices`
  - `[agent_offline].stop_vllm_before_smoke`
  - `[managed_vllm].preferred_port`
  - `[managed_vllm].randomize_port`
- 训练速度与质量：
  - `[training_pipeline].stage1_cutoff_len`
  - `[training_pipeline].num_train_epochs`
  - `[training_pipeline].per_device_train_batch_size`
  - `[automation].minimum_feedback_samples`
- 推理与 smoke：
  - `[online_inference].base_url`
  - `[online_inference].model_name`
  - `[agent_offline].smoke_timeout_seconds`
  - `[agent_offline].smoke_reply_log_dir`
- 部署输出：
  - `[deployment].current_adapter_pointer_path`
  - `[deployment].serving_model_output_path`
  - `[deployment].merge_base_model`

## 本机建议

### 当前 4 卡机器推荐

- `managed_vllm.cuda_visible_devices = "0"`
- `training_pipeline.cuda_visible_devices = "1,2,3"`
- 这样 GPU0 常驻在线 vLLM，GPU1-3 供自动训练做 DDP
- `cuda_visible_devices` 的逗号分卡数会直接决定训练的 `nproc_per_node`
- 如果训练卡和部署卡显式不重叠，automation 不会主动停掉 managed vLLM

### V100 16G 快速验证

- `stage1_cutoff_len = 2048`
- `num_train_epochs = 1`
- `per_device_train_batch_size = 1`
- `stop_vllm_before_smoke = true`
- `minimum_feedback_samples = 5`

### V100 16G 平衡模式

- `stage1_cutoff_len = 2304`
- `num_train_epochs = 2`
- `per_device_train_batch_size = 1`
- `stop_vllm_before_smoke = true`
- `minimum_feedback_samples = 20`

### 单机高质量模式

- `stage1_cutoff_len = 3072`
- `num_train_epochs = 3`
- `per_device_train_batch_size = 1`
- `stop_vllm_before_smoke = false`
- `minimum_feedback_samples = 20` 或更高

## 为什么这个入口适合 agent

- 只需要改一份 TOML，agent 就能同时处理环境、训练、推理和部署路径
- smoke 直接复用线上推理 client，不是另一套近似 mock
- teacher generation、batch、cycle 都能通过 `AIR_READING_CONFIG_PATH` 读取同一份离线配置
- 输出会落到独立 run 目录，agent 可以读取 `result.json` 做下一步决策

## 最小工作流

1. 从 [offline_agent_config.template.toml](/home/tcmofashi/chatbot/MaiBot/plugins/air_reading_plugin/offline/offline_agent_config.template.toml) 复制一份到 [offline_agent_config.local.toml](/home/tcmofashi/chatbot/MaiBot/plugins/air_reading_plugin/offline/offline_agent_config.local.toml)
2. 编辑本机实际配置 [offline_agent_config.local.toml](/home/tcmofashi/chatbot/MaiBot/plugins/air_reading_plugin/offline/offline_agent_config.local.toml)
3. 运行 `smoke`
4. 运行 `automation-smoke`
5. 读取 `result.json`，确认：
   - `automation_smoke_cycle` 成功
   - `restart_vllm` 成功
   - `smoke` 成功
6. 若 smoke 成功，再启动或恢复主程序

## 不要做的事

- 不要单独改一套离线 prompt
- 不要用假的短 prompt 做 smoke
- 不要绕开 `current_adapter_path.txt` 直接手改线上服务路径
- 不要把主配置里的真实 API key 再抄进模板，除非你明确要切 teacher provider
- 不要把模板文件当成运行配置
