# Air-Reading Teacher Service Design

这份设计文档描述当前 feedback-only teacher 服务。

## 目标

- 以 runtime capture 反馈样本为唯一输入
- 生成三阶段思维链监督
- 输出自然语言约束训练数据
- 支持断点续跑、增量处理和自动化批处理

## 输入

输入目录：

- `plugins/air_reading_plugin/data/runtime_captures/samples`

每条样本至少包含：

- 原始完整 `llm_prompt`
- bot 最终回复
- 回复前消息窗口
- 回复后消息窗口

## 处理阶段

### 阶段 A：样本加载

从 runtime capture 中恢复 teacher 所需上下文：

- 回复前上下文
- bot 历史回复
- 后续反馈

关键实现：

- [teacher_runtime_capture_loader.py](/home/tcmofashi/chatbot/MaiBot/plugins/air_reading_plugin/core/teacher_runtime_capture_loader.py)

### 阶段 B：三阶段 teacher

固定三轮：

1. 判断氛围与效果
2. 反思解释
3. 生成最终自然语言约束

关键实现：

- [teacher_llm.py](/home/tcmofashi/chatbot/MaiBot/plugins/air_reading_plugin/core/teacher_llm.py)

### 阶段 C：导出训练集

导出为 `pre_reply` 训练格式：

- `merged_teacher_output.jsonl`
- `train_lora.jsonl`

关键实现：

- [export_data.py](/home/tcmofashi/chatbot/MaiBot/plugins/air_reading_plugin/training/export_data.py)

## 目录结构

```text
plugins/air_reading_plugin/
├── data/
│   ├── runtime_captures/
│   │   └── samples/
│   ├── teacher_workdir/
│   │   └── feedback_air_reading_incremental/
│   └── air_reading_teacher/
│       └── pre_reply/
│           └── feedback/
├── core/
│   ├── teacher_llm.py
│   ├── teacher_data_generator.py
│   └── teacher_runtime_capture_loader.py
└── offline/
    ├── run_teacher_generation.py
    ├── export_teacher_dataset.py
    └── run_air_reading_batch.py
```

## 输出

当前标准输出只有 feedback 一套：

- `plugins/air_reading_plugin/data/air_reading_teacher/pre_reply/feedback/merged_teacher_output.jsonl`
- `plugins/air_reading_plugin/data/air_reading_teacher/pre_reply/feedback/train_lora.jsonl`

## 自动化要求

- 增量发现新样本
- teacher 只处理新样本或失败补跑样本
- 导出与训练保持同一份反馈数据契约

## 当前原则

- 训练数据必须来自真实反馈
- teacher 输出必须是自然语言约束，不是 JSON tag
- offline 与 online 必须共享同一份 prompt 契约
