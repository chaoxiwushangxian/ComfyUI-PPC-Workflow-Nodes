# ComfyUI Yunlu Reference Tools

三个用于多参考图视频工作流的 ComfyUI 固定节点。

| 节点 | 类名 | 用途 |
| --- | --- | --- |
| 参考图路由 | `YunluReferenceImageRouter` | 根据每镜路由数据，从九个输入图槽选择并排序。支持明确的裁图覆盖和空槽。只请求被选中的输入。 |
| 参考音色路由 | `YunluReferenceVoiceRouter` | 根据每镜路由数据，从三个音色输入槽选择并排序。支持无音色输入。 |
| 跨镜参考图 VAE 缓存 | `PPCOrderImageReferenceVAEV1` | 在同一任务内复用相同参考图的 VAE 编码结果。保留每镜的参考图顺序。像素、尺寸或数据类型变化后重新编码。 |

## 本地安装

把仓库克隆或解压到 `ComfyUI/custom_nodes/ComfyUI-Yunlu-Reference-Tools`，再启动 ComfyUI。使用 ComfyUI 自带的 PyTorch 环境。云端托管环境需由平台加载对应节点。

## 路由节点接线

两个路由节点都接收 `routing_json`。参考图用 `route_slot_1` 到 `route_slot_9` 指定每个输出使用的输入槽，参考音色用 `route_audio_slot_1` 到 `route_audio_slot_3` 指定。索引从 1 开始，0 表示空槽。某个 `crop_N` 为 true 时，该图输出采用已接线的 `cropped`。未用输出默认空槽。

例如，`{"route_slot_1":2,"route_slot_2":1,"route_audio_slot_1":1}` 表示第一张参考图取图槽 2，第二张取图槽 1，第一路音色取音色槽 1。

## 缓存节点接线

将原 VAE 接到缓存节点，再把缓存节点的 VAE 输出接到各镜共用的 H3 参考条件生成节点。保留原 VAE 到解码、关键帧及其他分支的接线。缓存节点只存储符合条件的单张 RGB 浮点图像编码结果。缓存按任务隔离，容量设有上限。关闭 `enabled` 可用原 VAE 做同条件对照。

## 验证范围

本机验证用原生 H3 条件节点和模拟编码器，五镜轮换同五张图时，参考图 VAE 调用从 25 次降到 5 次，逐镜编码输出与参考图顺序一致。真实整片提速、云端费用和生成画质以目标平台的同条件成片验证为准。

