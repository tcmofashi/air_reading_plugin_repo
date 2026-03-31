# Air-Reading Pipeline Runbook

这份 runbook 只描述当前真实在用的 feedback-only 主线。

## 1. 在线链路

主回复链：

```text
replyer 生成完整 reply prompt
  -> POST_LLM
  -> 0.8B Air-Reading 生成自然语言约束
  -> 将约束插入拟人化要求前
  -> glm-5 生成最终回复
  -> AFTER_LLM 创建 runtime capture
  -> ON_MESSAGE / 后台 finalizer 补齐前后消息
```

关键文件：

- 在线注入：[air_reading_post_llm_handler.py](/home/tcmofashi/chatbot/MaiBot/plugins/air_reading_plugin/handlers/air_reading_post_llm_handler.py)
- 在线 client：[air_reading_online_client.py](/home/tcmofashi/chatbot/MaiBot/plugins/air_reading_plugin/core/air_reading_online_client.py)
- prompt 注入：[replyer_replay_prompt.py](/home/tcmofashi/chatbot/MaiBot/plugins/air_reading_plugin/core/replyer_replay_prompt.py)
- 采样存储：[runtime_capture_storage.py](/home/tcmofashi/chatbot/MaiBot/plugins/air_reading_plugin/core/runtime_capture_storage.py)

## 2. 训练数据来源

唯一来源：

- `plugins/air_reading_plugin/data/runtime_captures/samples`

## 3. Teacher 三阶段

三阶段始终是：

1. 判断氛围与效果
2. 反思解释
3. 生成自然语言约束

核心文件：

- [teacher_llm.py](/home/tcmofashi/chatbot/MaiBot/plugins/air_reading_plugin/core/teacher_llm.py)
- [teacher_runtime_capture_loader.py](/home/tcmofashi/chatbot/MaiBot/plugins/air_reading_plugin/core/teacher_runtime_capture_loader.py)
- [teacher_data_generator.py](/home/tcmofashi/chatbot/MaiBot/plugins/air_reading_plugin/core/teacher_data_generator.py)

当前 workdir：

- `plugins/air_reading_plugin/data/teacher_workdir/feedback_air_reading_incremental`

## 4. 导出与训练

导出目录：

- `plugins/air_reading_plugin/data/air_reading_teacher/pre_reply/feedback`

训练 preset：

- `feedback_pre_reply`

关键文件：

- [export_data.py](/home/tcmofashi/chatbot/MaiBot/plugins/air_reading_plugin/training/export_data.py)
- [presets.py](/home/tcmofashi/chatbot/MaiBot/plugins/air_reading_plugin/training/presets.py)
- [train_lora.py](/home/tcmofashi/chatbot/MaiBot/plugins/air_reading_plugin/training/train_lora.py)

## 5. 自动化主线

自动化现在固定做：

1. finalize 过期 capture
2. 快照本轮新增 feedback 样本
3. 跑 feedback teacher
4. 导出 feedback 训练集
5. 新增样本达到阈值时触发 stage1 训练
6. 生成四路 replay 报告
7. merge serving 模型
8. promote 当前 adapter
9. 重启受管 vLLM

关键文件：

- [air_reading_automation_service.py](/home/tcmofashi/chatbot/MaiBot/plugins/air_reading_plugin/core/air_reading_automation_service.py)
- [run_air_reading_batch.py](/home/tcmofashi/chatbot/MaiBot/plugins/air_reading_plugin/offline/run_air_reading_batch.py)
- [run_air_reading_cycle.py](/home/tcmofashi/chatbot/MaiBot/plugins/air_reading_plugin/offline/run_air_reading_cycle.py)

## 6. 报告门槛

新模型上线前唯一门槛是四路 replay 报告：

1. 不加约束
2. 未训练基模
3. 上一代 best
4. 新模型

报告目录：

- `plugins/air_reading_plugin/data/replyer_replay_reports`

## 7. 部署

当前部署路径：

- current adapter 指针：
  [current_adapter_path.txt](/home/tcmofashi/chatbot/MaiBot/plugins/air_reading_plugin/deployment/current_adapter_path.txt)
- serving 模型：
  `plugins/air_reading_plugin/models/air_reader_pre_reply_mixed_constraint_serving`

相关文件：

- [merge_adapter.py](/home/tcmofashi/chatbot/MaiBot/plugins/air_reading_plugin/deployment/merge_adapter.py)
- [promote_adapter.py](/home/tcmofashi/chatbot/MaiBot/plugins/air_reading_plugin/deployment/promote_adapter.py)
- [start_vllm.sh](/home/tcmofashi/chatbot/MaiBot/plugins/air_reading_plugin/deployment/start_vllm.sh)

## 8. Offline 的角色

offline 只用于：

- 环境检查
- 自动化 smoke
- 配置调优

它不再是日常手工维护入口。真实维护主线是：

- 主程序自动采样
- 插件自动 batch / train / report / promote / restart

## 9. 排障优先级

如果链路异常，先查这四处：

1. `runtime_captures/samples` 是否还在增长
2. `online_inference/air_reading_inference.jsonl` 是否还有成功记录
3. 最新 `automation_cycle_*.log` 是否完成 batch / train / report
4. `current_adapter_path.txt` 与 serving 模型目录是否匹配
