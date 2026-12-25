# SceneRSI SenseCore 非交互式 CCI 与 ACP 操作手册

## 结论

项目已切换到 `SCO CLI` 的非交互式 profile 访问。工程师不需要重复网页登录，也不需要接触 AccessKey。当前 profile 已经通过只读 API 验证

- `SCO v2.0.6` 可用
- region 为 `cn-sh-01`
- zone 为 `cn-sh-01e`
- CCI 应用为 `app-lka5dnuw`
- CCI 状态为 `RUNNING`
- CCI 就绪副本为 `1/1`
- CCI 规格为 `0 GPU / 4 vCPU / 16 GiB`
- ACP API 可以查询已有任务

旧的 GPU CCI 不再使用。所有 GPU 任务继续提交 ACP。

## 凭据边界

凭据只允许存在于 SenseCore 托管 Secret、受保护的 SCO profile 或执行机安全环境中。禁止把 AccessKey 写入以下位置

- Git 仓库
- `.env` 文件
- Markdown 和实验回执
- 命令行明文参数
- ACP 启动脚本
- 日志和聊天消息

本轮聊天中曾经出现过一组 AccessKey。该组密钥应当立即在 SenseCore 控制台禁用并轮换。轮换后只需要更新受保护的 SCO profile，工程师无需重新登录。

## 统一入口

脚本路径为 `scripts/sensecore_operator.ps1`。脚本优先使用 `SCO_BIN`，其次使用用户目录下的 SCO 安装路径。输出只包含资源状态、任务 ID、worker ID 和本地回执路径，不输出凭据或完整任务启动脚本。

### API 健康检查

```powershell
& scripts\sensecore_operator.ps1 -Action Preflight
```

成功条件如下

- `authenticated_api` 为 `true`
- CCI 状态为 `RUNNING`
- CCI 就绪副本等于总副本
- ACP `api_reachable` 为 `true`
- `doctor_failures` 为 `0`

### CCI 状态

```powershell
& scripts\sensecore_operator.ps1 -Action CciStatus
```

### ACP 历史任务

```powershell
& scripts\sensecore_operator.ps1 -Action AcpList
```

### ACP 任务详情

```powershell
& scripts\sensecore_operator.ps1 -Action AcpDescribe -JobName <job-name>
```

### ACP worker 详情

```powershell
& scripts\sensecore_operator.ps1 -Action AcpWorkers -JobName <job-name>
```

### 等待任务结束

```powershell
& scripts\sensecore_operator.ps1 -Action AcpWait -JobName <job-name> -PollSeconds 30 -TimeoutMinutes 180
```

终态包括 `SUCCEEDED`、`FAILED`、`STOPPED`、`DELETED` 和 `SUSPENDED`。脚本不会因普通配额不足自动重复提交，避免重复消耗资源和制造多个不可区分的实验任务。

## ACP 提交

提交需要一个不含密钥的 JSON 文件。示例结构如下

```json
{
  "job_name": "scene-rsi-next-round",
  "aec2_name": "computing-cluster-01e",
  "container_image_url": "registry.cn-sh-01.sensecore.cn/ccr-zhicheng-02/scene_vlm:lwz-workspace-20260611125259",
  "training_framework": "pytorch",
  "worker_spec": "1XN6lS-80GB",
  "worker_nodes": 1,
  "priority": "NORMAL",
  "quota_type": "RESERVED",
  "storage_mount": [
    "019e44de-4a63-7991-9db4-f22c3ff4cd78:/mnt/afs"
  ],
  "command": [
    "cd /mnt/afs/task3_2/L202500276_lwz/projects/Task3.2-dev_lwz_pre_merge_v2",
    "RUN_ID=scene_rsi_next bash tmp/acp/acp_scene_rsi_r4_sfs.sh"
  ],
  "env": {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1"
  }
}
```

提交命令如下

```powershell
& scripts\sensecore_operator.ps1 `
  -Action AcpSubmit `
  -JobSpecPath .\tmp\local_only\scene_rsi_next_acp.json `
  -Confirm
```

正式提交前可以只验证命令构造，不创建 ACP 任务

```powershell
& scripts\sensecore_operator.ps1 `
  -Action AcpSubmit `
  -JobSpecPath .\tmp\local_only\scene_rsi_next_acp.json `
  -DryRun
```

如果要让任务等待临时配额，额外添加 `-WaitForQuota`。默认行为是立即返回平台错误，工程师据此记录实际原因并停止无效重试。

## CCI 运行时地址

当前 CCI 的集群内服务地址固定为

```text
app-fb23fd5b0d534204b9719f4cbfc67483.ns-zhicheng-07d84deb.svc.cluster.local
```

该地址只用于已经建立集群网络路由的运行时访问。它不能创建、启动、停止或查询 CCI 应用。CCI 生命周期统一使用 `SCO CLI`。

## 回执与审计

脚本默认把轻量回执写入当前用户的本地状态目录。回执包含以下内容

- operation
- profile 名称
- region 和 workspace
- CCI 状态或 ACP 任务名称、UID、状态
- worker 数量
- 时间戳

回执不包含凭据、任务环境变量、完整启动脚本或大体积日志。实验工程师只需要接收任务参数和回执路径，不需要管理登录状态。

## 失败处理

| 现象 | 处理方式 |
|---|---|
| `SCO CLI was not found` | 设置 `SCO_BIN` 或重新打开终端以加载用户 PATH |
| `SCO doctor` 出现 fail | 先修复 CLI 安装或 profile，不提交 ACP |
| CCI 非 `RUNNING` | 由 PI 通过 `CciStart` 处理，工程师不自行改资源 |
| ACP 返回 quota 或 worker 配置错误 | 保存原始平台回执，调整资源规格后只提交一次 |
| ACP 任务出现 `FAILED` | 使用 `AcpDescribe` 和 `AcpWorkers` 读取事实，再决定是否重跑 |
| AccessKey 失效 | 只更新受保护 profile，代码和实验脚本保持不变 |

## 复核记录

本操作链路已完成只读验证。当前 CCI 查询和 ACP 任务查询均由 `SCO CLI` 经 profile 认证完成。尚未通过统一脚本提交新 ACP 任务，因此没有产生新的任务或资源消耗。
