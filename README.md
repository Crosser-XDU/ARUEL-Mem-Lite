<p align="center"><img src="assets/aurel-mem-lite-icon.png" width="140" alt="AUREL-Mem-Lite 图标"></p>

<h1 align="center">AUREL-Mem-Lite</h1>

<p align="center"><strong>轻量多模态记忆服务</strong></p>
<p align="center">图文写入 · 混合检索 · 原始证据交付</p>
<p align="center"><code>v2.0.0-lite</code> · <code>Python 3.12 推荐</code> · <code>FastAPI</code> · <code>SQLite</code></p>

<p align="center">
  <a href="#快速开始">快速开始</a> ·
  <a href="#接口用法">接口用法</a> ·
  <a href="#运行边界">运行边界</a> ·
  <a href="#测试与验证">测试与验证</a> ·
  <a href="#文档与研究来源">文档与研究来源</a>
</p>

## 项目简介

AUREL-Mem-Lite 是面向多模态记忆评测的 **Add / Search 服务**，支持文字与图片写入、混合检索，以及带来源信息的原始图文交付。Search 返回相关证据，由调用方或评测端的回答模型完成作答。

项目从 [AUREL-Mem](https://github.com/Crosser-XDU/AUREL-Mem) 派生。Lite 主要调整写入阶段的信息处理方式，检索沿用原版的多视角 BM25、稠密向量召回、加权 RRF、有限关系与会话邻接扩展，以及时间和多样性排序。

> **命名说明：** GitHub 仓库名为 `ARUEL-Mem-Lite`；程序、健康检查及文档中的方法名为 `AUREL-Mem-Lite`。

## 功能概览

| 环节 | 说明 |
| --- | --- |
| 图文写入 | 接收纯文本或有序图文消息，保存原文、原图及来源位置 |
| 信息处理 | 纯文本直接建索引；已有明确图像描述时按图跳过抽取；未覆盖或存在歧义的图片进入模型处理 |
| 混合检索 | 融合原文、结构化语义、视觉 / OCR 三路 BM25 与稠密向量排名 |
| 证据组织 | 有限扩展关联记录，并结合时间、覆盖与冗余因素排序 |
| 证据交付 | 按预算返回原始图文、来源标识与时间，不生成最终答案 |
| 持久化 | 使用 SQLite，支持按用户标识隔离数据、请求幂等和事务提交 |

### 写入处理规则

| Add 输入 | 抽取策略 | 保存与索引 |
| --- | --- | --- |
| 纯文本，包括简短回复 | 跳过聊天模型抽取 | 保存完整原文，直接建立文字索引；启用向量检索时生成 Embedding |
| 图片已有明确、非空的 `Image Caption:` | 跳过对应图片的视觉抽取 | 使用已有描述建索引，保留原图，并记录描述未经图文一致性核验 |
| 图片缺少描述、描述为空或对应关系有歧义 | 对需要处理的图片调用模型 | 保存提取字段与原始证据，保留来源映射、格式校验与错误重试 |

多图消息按图片逐一匹配：描述需要位于对应图片前一个文字 part；明确匹配的图片可跳过，未覆盖图片继续处理。单图接受唯一、非空的明确描述。存在歧义时保守回退，不将共享描述分配给所有图片。`Image Caption` 标签支持大小写、空格、下划线、连字符，以及 `:` / `：`。

纯文本和完整描述快路径不额外生成 `facts`、`entities` 或 `state_updates`，这些派生数组保持为空。启用向量检索时，所有消息仍会生成 Embedding。写入方式改变会影响索引字段与向量输入；检索代码保持不变，不代表检索结果或质量一定相同。更多细节见 [Lite 方法说明](docs/lite-method.md)。

## 快速开始

适用于 **Linux / macOS**，推荐使用 **Python 3.12**。模型通过 OpenAI 官方 Python SDK 的兼容接口在配置的 API 服务端运行，无需本地 GPU 或模型权重。

### 1. 安装

```sh
git clone https://github.com/Crosser-XDU/ARUEL-Mem-Lite.git
cd ARUEL-Mem-Lite

python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

### 2. 配置

编辑 `.env`，填写自己的模型凭证和独立的记忆服务令牌。以下凭证均为占位符：

```dotenv
OPENAI_API_KEY=replace-with-your-model-api-key
OPENAI_API_BASE=https://api.gpt.ge/v1
OPENAI_MODEL=gpt-4o-mini

EMBEDDING_ENABLED=true
EMBEDDING_API_KEY=
EMBEDDING_API_BASE=
EMBEDDING_MODEL=text-embedding-v4
OPENAI_EMBEDDING_DIMENSIONS=1024

MEMORY_API_TOKEN=replace-with-your-own-service-token
MEMORY_DB=data/memory.sqlite3
LLM_CONCURRENCY=4
UPSTREAM_TIMEOUT=60
EXTRACTION_OUTPUT_MODE=auto
RETRIEVAL_LIMIT=32
```

| 配置项 | 说明 |
| --- | --- |
| `OPENAI_API_BASE` | 上方为可更换的兼容网关示例，并非 OpenAI 官方端点 |
| `EMBEDDING_API_KEY` / `EMBEDDING_API_BASE` | 留空时分别使用聊天模型的 Key / Base URL，也可配置独立向量服务 |
| `EMBEDDING_MODEL` / `OPENAI_EMBEDDING_DIMENSIONS` | 示例使用 `text-embedding-v4`、1024 维；服务端须实际支持该模型和维度，失败时不会静默替换模型 |
| `MEMORY_API_TOKEN` | 客户端访问本服务使用的令牌，与模型 API Key 分开 |
| `MEMORY_DB` | SQLite 文件路径，默认 `data/memory.sqlite3`；可改为持久化绝对路径 |
| `ENV_FILE` | 默认读取仓库根目录 `.env`，可用此变量指定其他文件；已有进程环境变量优先 |

请替换占位符，并将 `.env`、数据库及日志保留在公开仓库之外。使用官方 SDK 不会自动获得所配置模型的访问权限。

### 3. 启动服务

以单个应用 worker 启动：

```sh
MEMORY_HOST=127.0.0.1 MEMORY_PORT=18090 \
  PYTHON_BIN="$PWD/.venv/bin/python" bash scripts/run.sh
```

运行多个独立实例时，请分别配置端口和数据库。

### 4. 检查服务

另开终端执行：

```sh
curl -fsS http://127.0.0.1:18090/healthz
```

健康检查表示应用存活及配置是否存在，不验证上游凭证、额度或每个模型调用的可用性。

## 接口用法

本地示例地址：`http://127.0.0.1:18090`。

| 方法 | 路径 | 用途 | 认证 |
| --- | --- | --- | --- |
| `POST` | `/add` | 写入记忆 | 配置服务令牌后需要 |
| `POST` | `/search` | 检索并返回证据 | 配置服务令牌后需要 |
| `GET` | `/healthz` | 检查服务状态 | 无需认证 |

Add / Search 支持 `Authorization: Token <令牌>` 和 `Authorization: Bearer <令牌>`。先在客户端终端设置令牌：

```sh
MEMORY_TOKEN='replace-with-your-own-service-token'
```

### 写入文字

以下请求会写入独立的演示记录；启用向量检索时，会调用已配置的向量 API。

```sh
curl -fsS http://127.0.0.1:18090/add \
  -H "Authorization: Token $MEMORY_TOKEN" \
  -H 'Content-Type: application/json' \
  --data '{
    "request_id": "demo-add-001",
    "user_id": "demo-user",
    "session_id": "demo-session",
    "messages": [
      {
        "role": "user",
        "timestamp": 1704067200000,
        "content": "我的蓝色望远镜放在书房。"
      },
      {"role": "assistant", "content": "记住了。"}
    ]
  }'
```

成功响应：

```json
{
  "success": true,
  "request_id": "demo-add-001",
  "user_id": "demo-user",
  "session_id": "demo-session"
}
```

- `timestamp` 可省略；提供时使用 Unix 毫秒。
- `role` 支持 `user` 和 `assistant`。
- 同一用户下，相同 `request_id` 和相同内容可幂等重试；复用该 ID 提交不同内容返回 `409`。
- Add 在抽取、向量生成和数据库事务全部成功后才返回成功；上游失败不会提交部分消息。

### 检索证据

```sh
curl -fsS http://127.0.0.1:18090/search \
  -H "Authorization: Token $MEMORY_TOKEN" \
  -H 'Content-Type: application/json' \
  --data '{
    "user_id": "demo-user",
    "query": "望远镜放在哪里？",
    "top_k": 5
  }'
```

响应结构如下，实际 ID、内容和分数由检索结果决定：

```json
{
  "data": [
    {
      "id": "record-id",
      "content": "[Evidence ... | role=user | source_time=...]\n我的蓝色望远镜放在书房。",
      "score": 0.03,
      "created_at": "2024-01-01T00:00:00Z"
    }
  ]
}
```

| 字段或行为 | 说明 |
| --- | --- |
| `content` | 文字或有序多模态 content parts；图像证据包含原始图片 Data URI |
| `score` | 排序分数，不是正确率或概率 |
| 空结果 | 返回 `{"data": []}` |
| `options` | 可选的 `["...", "..."]` 数组，仅用于扩展检索文字，不用于选择答案 |
| 模型调用 | 纯文本查询在启用向量检索时生成查询向量；图片查询先生成视觉特征描述，再检索证据 |

Search 不返回 `answer` 字段，最终答案由调用方生成。

### 图片输入

图片使用 OpenAI Chat Completions 风格的 content parts。将消息的 `content` 替换为以下数组，并将 `<BASE64>` 替换为实际图片编码：

```json
[
  {
    "type": "text",
    "text": "Image Caption: 一只带白色星形图案的红色杯子。"
  },
  {
    "type": "image_url",
    "image_url": {
      "url": "data:image/png;base64,<BASE64>",
      "detail": "high"
    }
  }
]
```

Add 中的图片缺少明确描述标签，或仅附普通文字时，进入模型抽取路径。Search 的 `query` 也支持相同的图文数组；含图查询仍会进行视觉特征描述，不应用 Add 的跳过规则。

仅接受内联 **JPEG、PNG、WebP**，不接受远程图片 URL。

## 运行边界

| 项目 | 限制或默认值 |
| --- | --- |
| 单次 Add 消息数 | 最多 1024 条 |
| HTTP 请求体 | 最多 48 MiB |
| 单张输入图片 | 最多 10 MiB、4000 万像素；不接受动画 |
| 一次 Add / Search 的输入图片总量 | 最多 30 MiB |
| `top_k` | 接收 1–100；默认实际检索上限为 32 |
| 返回图片预算 | 默认最多 12 张、合计 30 MiB |
| 返回文本预算 | 默认最多 100,000 个字符 |
| 单条向量输入 | 最多 8,000 个字符；完整原文仍保存并用于 BM25 |

达到交付预算时会标明省略或截断，原始存储不随之删除。图片向量来自已有描述或提取文字，不是直接对像素进行 CLIP / SigLIP 式联合嵌入。

SQLite 用于持久化；Search 读取该用户的索引并在进程内排名。当前尚未建立大规模吞吐或长期容量保证。整体耗时还受 Embedding、网络、磁盘和客户端发包速度影响，减少抽取调用不等于固定倍数的整体加速。

## 测试与验证

在仓库根目录、激活虚拟环境后执行：

```sh
python -m pytest -q -p no:cacheprovider tests
```

测试使用合成消息与图片、临时数据库和 HTTP MockTransport，无需真实模型凭证或评测数据。主要覆盖：

- 纯文本直存、图像描述跳过、逐图局部回退与来源顺序；
- 官方 SDK 请求序列化、格式兼容与拒绝、向量维度校验；
- 原始图文交付、按用户标识隔离、请求幂等与失败回滚；
- 继承的混合检索、关系扩展及排序行为。

| 记录日期 | Python 版本 | 测试结果 |
| --- | --- | --- |
| 2026-10-30 | 3.12.13 | **364 passed · 48 subtests passed** |

详见 [验证记录](docs/validation.json)。这些结果验证所测接口与行为，不代表多模态记忆准确率或正式排行榜成绩。Lite 尚未通过完整评测或消融实验证明与原版质量相同，不借用原版或参考论文的成绩，也不主张新的检索算法。

## 部署

| 场景 | 参考文件 |
| --- | --- |
| 本地运行 | [启动脚本](scripts/run.sh) |
| Linux 后台服务 | [systemd 示例](scripts/fusion-memory.service) |
| 公网 HTTPS 反向代理 | [Caddy 示例](deploy/Caddyfile.example) |

请按实际安装路径、端口与数据库位置调整部署配置。

<details>
<summary>已部署接口</summary>

| 接口 | URL |
| --- | --- |
| Add | `https://139.196.16.167/lite/add` |
| Search | `https://139.196.16.167/lite/search` |
| Health | `https://139.196.16.167/lite/healthz` |

Add / Search 需要该部署授权的记忆服务令牌，公开仓库不包含它。自托管实例使用自己的令牌与数据库。这些地址不是运行本项目的必要依赖，也不构成长期可用性承诺。

</details>

## 文档与研究来源

| 文档 | 内容 |
| --- | --- |
| [Lite 方法说明](docs/lite-method.md) | 写入规则、检索流程与实现边界 |
| [抽取输出格式](docs/output-format-v1.1.md) | 结构化输出、格式校验与兼容处理 |
| [研究披露](docs/research-disclosure.md) | 参考论文、官方代码、实现归属与许可说明 |
| [研究记录](docs/research.md) | 原版的源码研究与设计迁移记录 |
| [研究清单](docs/research-manifest.json) | 锁定的参考仓库提交与来源信息 |

原版研究了 M2A、V-Mem、ATM-Bench / SGM、GraphMemix、TAME、Omni-SimpleMem 与 DeliverMem。Lite 继承独立编写的工程实现，未打包或运行这些参考仓库，不是七篇论文的完整复现。TAME 的 GPL 参考源码未被复制，也不是运行依赖。

参考仓库的许可证不自动决定本项目的许可证，运行依赖分别适用其自身许可。
