# Air-Reading Training Environment

这份文档只描述当前在用的一阶段 feedback 训练环境。

## 当前训练目标

- 数据来源：`runtime_captures/samples`
- teacher 输出：自然语言约束
- 训练格式：`pre_reply`
- 训练阶段：仅 `feedback_pre_reply`

## 关键入口

- 训练 preset：[presets.py](/home/tcmofashi/chatbot/MaiBot/plugins/air_reading_plugin/training/presets.py)
- 训练入口：[train_lora.py](/home/tcmofashi/chatbot/MaiBot/plugins/air_reading_plugin/training/train_lora.py)
- 固定脚本：[run_feedback_pre_reply.sh](/home/tcmofashi/chatbot/MaiBot/plugins/air_reading_plugin/training/run_feedback_pre_reply.sh)

## 当前数据路径

- teacher workdir：
  `plugins/air_reading_plugin/data/teacher_workdir/feedback_air_reading_incremental`
- 导出训练集：
  `plugins/air_reading_plugin/data/air_reading_teacher/pre_reply/feedback/train_lora.jsonl`

## 当前模型路径

- LoRA 输出：
  `plugins/air_reading_plugin/models/air_reader_pre_reply_feedback_constraint_lora`
- serving 模型：
  `plugins/air_reading_plugin/models/air_reader_pre_reply_mixed_constraint_serving`

## 推荐启动方式

### 固定脚本

```bash
bash plugins/air_reading_plugin/training/run_feedback_pre_reply.sh
```

### Python CLI

```bash
python -m plugins.air_reading_plugin.training.train_lora \
  --preset feedback_pre_reply \
  --model_name_or_path Qwen/Qwen3.5-0.8B
```

## 常用调参

- `cutoff_len`
  默认用 `3072`，显存紧时可降到 `2304` 或 `2048`
- `num_train_epochs`
  自动训练默认较高，做 smoke 时建议降到 `1`
- `per_device_train_batch_size`
  当前默认 `1`
- `gradient_accumulation_steps`
  用于换取单卡可训的等效 batch

## 环境建议

### 当前 4x V100 16G 推荐分工

- 在线部署：
  - `[managed_vllm].cuda_visible_devices = "0"`
- 自动训练：
  - `[training_pipeline].cuda_visible_devices = "1,2,3"`
- 训练入口会按 `cuda_visible_devices` 的卡数自动设置 `torchrun --nproc_per_node`
- 当部署卡与训练卡显式不重叠时，automation 会保留在线 vLLM，不再为训练整机停服

### V100 16G 快速 smoke

- `cutoff_len = 2048`
- `num_train_epochs = 1`
- `per_device_train_batch_size = 1`

### V100 16G 正常自动训练

- `cutoff_len = 2304` 或 `3072`
- `num_train_epochs = 2` 或 `3`
- `per_device_train_batch_size = 1`

## 原则

- offline 配置只用于环境检查和 smoke
- online 自动化才是长期维护主线
- offline 与 online 必须使用同一份训练契约和同一份在线推理契约
