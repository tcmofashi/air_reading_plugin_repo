# air_reading_plugin 文档索引

## 当前状态

状态说明（2026-03-28）：

- `air_reading_plugin` 只是历史目录名，当前插件主线已经统一为 `Air-Reading`。
- 当前链路聚焦于：运行时采样、三阶段教师生成、自然语言约束训练、前置约束注入、四路消融报告与自动上线循环。
- 设计、训练、部署和评估都应以 Air-Reading 文档为准，不再使用旧的回复控制语义。
- 当前自动主线已经从插件启动后定时执行：增量反馈处理、自动训练、四路消融报告、自动上线和 0.8B 服务维护。
- 当前默认部署策略是插件自托管 vLLM；不再依赖复用外部已有服务。

如果不同文档之间存在方向性冲突，以 Air-Reading 相关文档为准。

## 文档导航

- [Air-Reading 在线反馈优化全流程与工具链梳理](./air_reading_pipeline_runbook.md)
  说明当前真实在线链路、runtime capture、离线 teacher、训练、四路消融报告、自动 promote/restart 和常用脚本入口。
- [Air-Reading Offline Agent README](./offline_agent_readme.md)
  说明如何通过一份离线配置，让 AI agent 在本机环境里完成自动化链路 smoke、vLLM 重启和在线推理检查，并尽量与线上保持同一条链路。
- [Air-Reading Module 设计文档](./air_reading_schema_v1.md)
  说明 Air-Reading 的定位、输出 schema、注入方式和训练闭环。
- [Air-Reading 教师数据生成服务设计](./air_reading_teacher_service_design.md)
  说明如何从历史 `reply` 数据生成 Air-Reading 教师标签。
- [Air-Reading 训练环境](./air_reading_training_environment.md)
  说明当前本地训练环境、训练入口和阶段 preset。
- [Air-Reading 模块冷启动测试流程](./air_reading_coldstart_guide.md)
  说明从数据准备、训练、部署到验证的完整冷启动路径。
