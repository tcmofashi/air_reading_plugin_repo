# Air-Reading Coldstart Guide

当前 coldstart 已经收口为 feedback-only。

主线流程：

```text
群聊真实回复
  -> runtime capture 前后 3 分钟采样
  -> teacher 三阶段生成
  -> 导出 feedback 训练集
  -> stage1 feedback 训练
  -> merge serving 模型
  -> promote + 重启 vLLM
```

## 数据来源

唯一训练来源：

- `feedback`
  来自 `plugins/air_reading_plugin/data/runtime_captures/samples`

teacher 与训练都只消费这些带前后反馈的 runtime capture 样本。

## 最小冷启动步骤

### 1. 先确认采样在增长

检查：

- `plugins/air_reading_plugin/data/runtime_captures/samples`
- `plugins/air_reading_plugin/data/runtime_captures/active_sessions.json`

### 2. 生成 feedback teacher 数据

```bash
python -m plugins.air_reading_plugin.offline.run_teacher_generation \
  --source_type feedback \
  --source_path plugins/air_reading_plugin/data/runtime_captures/samples \
  --output_dir plugins/air_reading_plugin/data/teacher_workdir/feedback_air_reading_incremental \
  --concurrency 100
```

### 3. 导出训练集

```bash
python -m plugins.air_reading_plugin.offline.export_teacher_dataset \
  --workdir plugins/air_reading_plugin/data/teacher_workdir/feedback_air_reading_incremental \
  --output_dir plugins/air_reading_plugin/data/air_reading_teacher/pre_reply/feedback \
  --train_format pre_reply
```

### 4. 训练 stage1 feedback 模型

```bash
bash plugins/air_reading_plugin/training/run_feedback_pre_reply.sh
```

### 5. 合并并上线

推荐直接走自动链路：

```bash
python -m plugins.air_reading_plugin.offline.run_air_reading_cycle \
  --config-path plugins/air_reading_plugin/config.toml
```

## 目录约定

- teacher workdir：
  `plugins/air_reading_plugin/data/teacher_workdir/feedback_air_reading_incremental`
- feedback 训练集：
  `plugins/air_reading_plugin/data/air_reading_teacher/pre_reply/feedback`
- feedback LoRA 输出：
  `plugins/air_reading_plugin/models/air_reader_pre_reply_feedback_constraint_lora`
- serving 模型：
  `plugins/air_reading_plugin/models/air_reader_pre_reply_mixed_constraint_serving`

## 当前原则

- coldstart 只用真实反馈样本
- 自动化主线和手工兜底命令必须保持同一数据契约
