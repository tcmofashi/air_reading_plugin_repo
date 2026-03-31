# Air Reading Plugin

`air_reading_plugin` 的独立发布仓库。仓库根目录就是插件根目录，可直接放入 `MaiBot/plugins/air_reading_plugin`。

## 兼容性

当前版本已经把原先依赖 `MaiBot` 主程序补丁的三处逻辑收敛到插件侧：

- `MaiMessages.llm_messages` 缺失时，插件会在运行时补默认属性。
- `EventsManager` 事件转换阶段会由插件注入 `llm_messages`，不再要求主程序改 `events_manager.py`。
- `generator_api.rewrite_reply()` 在主程序没有原生采样钩子时，会由插件自动补上 runtime capture。

因此，这个版本的插件可以运行在未修改 `MaiBot` 主程序的宿主上；如果宿主已经打过同类补丁，插件会跳过重复注入。

当前仓库内容已经按 `/home/tcmofashi/chatbot/MaiBot` 回退到 `e078b13b2620503ac7037595c3828a372df64354` 后的宿主环境完成验证。

## 配置与安全

- `config.toml` 只保留可安全提交的默认值。
- 敏感配置请复制 `config.local.example.toml` 为 `config.local.toml` 后再填写。
- `.gitignore` 已忽略 `config.local.toml`、`data/`、`models/`、日志和本地运行产物。
- `offline/offline_agent_config.local.toml` 也被忽略，离线 agent 请继续使用模板文件派生本地配置。

## 使用方式

1. 将本仓库目录命名为 `air_reading_plugin`，放入 `MaiBot/plugins/`。
2. 复制 `config.local.example.toml` 为 `config.local.toml`，填入 API Key 和机器相关配置。
3. 按需启用 `config.toml` 或 `config.local.toml` 中的 `plugin.enabled`。
4. 启动 `MaiBot`，插件会在加载时自动安装兼容层。

更详细的运行、训练、离线评估说明见 [docs/README.md](./docs/README.md)。
