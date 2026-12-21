# Multi-Agent Medical Assistant

基于 LangGraph 的多智能体医疗问答助手，支持医学知识检索、联网搜索、胸片初步分析和语音交互。

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![License](https://img.shields.io/badge/License-Apache_2.0-green)](LICENSE)

项目会根据问题类型，把请求交给合适的 Agent：常见医学问题先查知识库，需要近期信息时联网搜索，上传胸片时进入图像分析流程。你可以通过网页连续提问，也可以查看、导出和管理历史对话。

> [!WARNING]
> 本项目用于学习、研究和原型验证，不是医疗器械，也不能代替医生诊断。模型回答和影像分析都可能出错；如有急症，请及时联系当地急救服务，请勿等待 AI 回复。

![多智能体医疗助手界面预览](assets/preview.png)

## 目录

- [主要功能](#主要功能)
- [工作流程](#工作流程)
- [快速开始](#快速开始)
- [本地运行（不使用 Docker）](#本地运行不使用-docker)
- [配置说明](#配置说明)
- [导入知识库](#导入知识库)
- [会话记录与隐私](#会话记录与隐私)
- [测试](#测试)
- [项目结构](#项目结构)
- [常见问题](#常见问题)
- [参与贡献](#参与贡献)
- [许可证与致谢](#许可证与致谢)

## 主要功能

| 功能 | 说明 |
| --- | --- |
| 医学问答 | 从医学文档中检索相关内容，结合大模型生成回答并提供来源 |
| 联网搜索 | 通过 Tavily 查找网页及近期信息；知识库检索置信度不足时可转入搜索 |
| 胸片分析 | 上传 PNG、JPG 或 JPEG 胸片，进行 COVID-19 / 正常二分类，结果默认需要人工确认 |
| 语音交互 | 接入 ElevenLabs，支持语音转文字和回答朗读 |
| 历史会话 | 新建、继续、重命名、导出为 JSON 或删除对话，刷新后可恢复当前会话 |
| 中英文支持 | 支持切换中英文，未手动选择时参考浏览器语言 |
| 模型设置 | 在页面中调整对话模型和嵌入服务，兼容 OpenAI 格式的接口 |
| 安全检查 | 对输入和输出进行检查；识别到危机场景时使用固定的应急提示 |

## 工作流程

```mermaid
flowchart TD
    A[文字、语音转写或图片输入] --> B[输入安全检查]
    B --> C{任务路由}
    C --> D[日常对话]
    C --> E[医学知识库检索]
    C --> F[联网搜索]
    C --> G[胸片分类]
    C --> H[固定应急提示]
    E -->|检索置信度不足| F
    G --> I[人工确认]
    D --> J[输出安全检查]
    E --> J
    F --> J
    I --> J
    J --> K[返回回答]
    H --> K
```

后端使用 FastAPI 提供接口，LangGraph 负责 Agent 调度，Qdrant 保存知识库向量，PyTorch 运行胸片分类模型，SQLite 保存会话记录。

## 快速开始

推荐使用 Docker Compose，省去本地安装图像、音频和文档解析依赖的步骤。首次构建需要下载 Python 依赖，部分模型也会在首次使用时下载，请保持网络畅通。

### 1. 获取代码

```bash
git clone https://github.com/tjz404/Medical-Agent.git
cd Medical-Agent
cp .env.example .env
```

### 2. 填写模型配置

编辑 `.env`，至少填写以下配置。值需要替换为你实际使用的服务信息，不能直接使用占位内容。

```dotenv
openai_api_key=your-chat-api-key
openai_base_url=https://your-chat-provider.example/v1
chat_model=your-chat-model
vision_model=your-vision-model

embedding_api_key=your-embedding-api-key
embedding_base_url=https://your-embedding-provider.example/v1
embedding_model=your-embedding-model
embedding_dim=1024
```

对话和嵌入可以使用不同的服务商。`embedding_dim` 必须是嵌入模型实际支持的维度，并与知识库向量维度一致。需要上传图片时，请使用支持图像输入的模型；当前图片类型识别使用 `chat_model`，不能只配置 `vision_model`。

### 3. 选择知识库存储方式

**本地体验：** 将 `config.yaml` 中 `environments.dev.rag.use_local` 改为 `true`。应用会使用嵌入式 Qdrant，把向量保存在 `data/qdrant_storage/`，无需额外启动数据库。首次问答前仍需[导入知识库](#导入知识库)。

**已有 Qdrant 服务：** 保持 `use_local: false`，并在 `.env` 中填写：

```dotenv
QDRANT_URL=http://your-qdrant-host:6333
QDRANT_API_KEY=your-qdrant-api-key
```

无鉴权的本地 Qdrant 可将 `QDRANT_API_KEY` 留空。`QDRANT_URL` 必须是应用所在环境能访问的地址，不能留空。仓库自带的 Compose 文件只启动应用，不会自动启动 Qdrant。

### 4. 启动应用

在项目根目录运行：

```bash
docker compose up --build
```

启动后访问：

- 网页界面：<http://localhost:8000>
- API 文档：<http://localhost:8000/docs>
- 健康检查：<http://localhost:8000/health>

Compose 会挂载当前项目目录，并在代码修改后自动重载，适合本地开发。后续启动使用 `docker compose up` 即可；按 `Ctrl+C` 停止，使用 `docker compose down` 移除容器。

<details>
<summary>不使用 Compose，单独构建和运行容器</summary>

```bash
docker build -t medical-assistant .
docker run -d --name medical-assistant-app -p 127.0.0.1:8000:8000 --env-file .env -v medical-conversations:/app/private -v medical-data:/app/data medical-assistant
```

两个数据卷分别保存会话记录和知识库相关文件，替换容器时请继续使用。若采用嵌入式 Qdrant，请在构建镜像前修改好 `config.yaml`；此方式不会同步宿主机后续的代码和配置修改。

</details>

## 本地运行（不使用 Docker）

不使用 Docker 时，建议使用 Python 3.11，并先安装 FFmpeg、OpenCV 和文档解析所需的系统依赖，具体可参考 [Dockerfile](Dockerfile)。

请先完成“快速开始”中的代码获取、`.env` 和 Qdrant 配置，再在项目根目录运行：

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --host 127.0.0.1 --port 8000 --reload
```

启动后访问 <http://localhost:8000>。Docker 镜像使用 CPU 版 PyTorch；本地安装若也只需要 CPU，可参考 Dockerfile 中的安装方式，避免下载不需要的 CUDA 依赖。

## 配置说明

- `.env`：API 密钥、服务地址、模型名称等配置，不要提交真实密钥。
- `config.yaml`：路由阈值、检索规则、人工确认、限流等业务参数。
- `config.py`：读取并组织配置，通常不需要修改。

常用的可选配置如下，完整示例见 [`.env.example`](.env.example)。

| 配置项 | 用途 |
| --- | --- |
| `TAVILY_API_KEY` | 启用 Tavily 网页搜索 |
| `ELEVEN_LABS_API_KEY` | 启用语音转写和朗读 |
| `HUGGINGFACE_TOKEN` | 在所用模型需要鉴权时访问 Hugging Face |
| `SETTINGS_PASSWORD` | 保护模型设置接口；对外部署时务必设置 |
| `EMERGENCY_REGION` | 指定部署所服务的地区 |
| `EMERGENCY_SERVICE_CONTACT` | 该地区的急救联系方式 |
| `SELF_HARM_CRISIS_CONTACT` | 该地区的心理危机援助联系方式 |

未设置 `EMERGENCY_REGION` 时，系统不会展示另外两项中的号码，而会提示联系当地服务，避免向不同地区的用户提供错误号码。

环境默认为 `dev`，也可通过进程环境变量 `APP_ENV` 选择 `staging` 或 `prod`。例如：

```bash
APP_ENV=prod uvicorn app:app --host 0.0.0.0 --port 8000
```

页面中的模型设置仅在当前进程内生效，重启后恢复 `.env` 中的值。需要长期保留的修改请写入 `.env`；更换嵌入模型或维度时，还需要重建对应的知识库。

## 导入知识库

仓库提供了示例医学文档，但不会在启动时自动生成向量索引。配置好嵌入服务后，先停止应用，再导入文档，避免嵌入式 Qdrant 被两个进程同时访问：

```bash
docker compose stop medical-assistant

# 导入目录内的文档（不递归子目录）
docker compose run --rm --no-deps medical-assistant python ingest_rag_data.py --dir data/raw

docker compose up
```

如需只导入单个文档，将 `--dir data/raw` 换成 `--file data/raw/brain_tumors_ucni.pdf`。本地 Python 环境下，停止应用后直接执行 `python ingest_rag_data.py --dir data/raw` 即可。

导入过程会解析文档、处理图片、切分内容并生成向量，可能调用外部模型并产生费用。首次使用可能还需要下载文档解析和检索相关模型。重复导入同一文件会新增内容，目前不会自动去重。

> [!CAUTION]
> 用于知识库引用的 `data/` 目录通过 Web 路径提供访问。不要把患者病历、个人身份信息、密钥或其他私密材料放入该目录。文档内容和图片也可能被发送给配置的模型服务，请先确认数据使用权限。

## 会话记录与隐私

左侧栏显示历史会话，移动端通过菜单按钮打开。新建对话会保留之前的记录；点击记录可继续提问，通过右键或更多菜单可以重命名、导出 JSON 或删除。

- 会话保存在 `private/conversations.sqlite3`，与公开的知识库目录分开，已排除在 Git 和 Docker 构建之外。
- Compose 通过项目目录挂载保留记录；单独运行容器时，请保留上面的 `medical-conversations` 数据卷。
- 历史记录依赖浏览器 Cookie，不是账号系统。清除 Cookie 或更换浏览器后无法访问原记录；共用同一浏览器配置的人可以查看这些对话。
- 数据库没有静态加密，导出的 JSON 也可能包含敏感医疗信息，请谨慎备份和分享。
- 图片会话只保存提问和分析文本，不在历史记录中保存原始图片。历史功能加入前的对话无法恢复。

对话内容、上传图片和语音可能发送到你配置的第三方服务。对外部署必须使用 HTTPS，当前会话 Cookie 设置了 `Secure` 和 `HttpOnly`；请勿直接用局域网 HTTP 地址替代本机 `localhost` 访问。正式部署还需自行补齐访问控制和数据保护措施，不能只依赖设置密码。

## 测试

在已安装依赖的 Python 环境中，从项目根目录运行：

```bash
python -m pytest tests/
```

测试目录中既有使用模拟对象的测试，也有调用真实模型和服务的集成测试。完整运行需要相应凭证、知识库及测试图片，可能产生 API 费用，不是完全离线的测试套件。

## 项目结构

```text
.
├── app.py                    # FastAPI 入口与接口
├── agents/
│   ├── agent_decision.py     # LangGraph 路由与工作流
│   ├── crisis_response.py    # 固定应急提示
│   ├── guardrails/           # 输入、输出安全检查
│   ├── rag_agent/            # 文档解析、检索与回答生成
│   ├── image_analysis_agent/ # 图片识别与胸片分类
│   └── web_search_processor_agent/ # 联网检索与结果整理
├── templates/                # 网页模板
├── static/                   # 前端静态资源
├── conversation_store.py     # 会话记录存储
├── monitoring/               # Agent 调用统计
├── ingest_rag_data.py        # 知识库导入入口
├── data/                     # 示例文档、索引与解析结果
├── private/                  # 运行时生成的私有会话数据库
├── tests/                    # 测试用例
├── config.yaml               # 业务配置
├── .env.example              # 环境变量示例
├── Dockerfile
└── docker-compose.yml
```

## 常见问题

**提示无法连接 Qdrant？**

先检查当前环境下的 `rag.use_local`。使用独立服务时，确认 `QDRANT_URL` 不为空、服务已启动且应用能访问。在应用容器内，`localhost` 指向容器自身，不是宿主机或另一个 Qdrant 容器。

**知识库提示不存在，或向量维度不匹配？**

新环境先执行文档导入。已有知识库必须使用建库时相同的嵌入模型和维度；更换模型后应备份原数据，再重新建库，不要直接混用新旧向量。

**上传图片失败？**

当前支持 PNG、JPG、JPEG，单张图片上限为 5 MB。确认 `chat_model` 支持图像输入，且胸片权重文件 `agents/image_analysis_agent/chest_xray_agent/models/covid_chest_xray_model.pth` 存在。

**语音或网页搜索不可用？**

分别检查 `ELEVEN_LABS_API_KEY`、`TAVILY_API_KEY` 以及网络连接。录音还需要浏览器麦克风权限和安全上下文，例如 `localhost` 或 HTTPS。

## 参与贡献

欢迎通过 [Issue](https://github.com/tjz404/Medical-Agent/issues) 反馈问题或提交 Pull Request。反馈时请附上复现步骤、运行环境和脱敏后的错误日志，不要上传 API 密钥、患者资料或完整的私密对话。

提交代码前请运行相关测试；涉及功能或配置变动时，也请同步更新说明。

## 许可证与致谢

本项目采用 [Apache License 2.0](LICENSE)。第三方库、模型权重和文档资料的使用仍需遵守各自的许可证及使用条款。

感谢原始项目 [souvikmajumder26/Multi-Agent-Medical-Assistant](https://github.com/souvikmajumder26/Multi-Agent-Medical-Assistant) 及相关开源工具。医学文献与参考资料见 [Agent 说明](agents/README.md#citations)。
