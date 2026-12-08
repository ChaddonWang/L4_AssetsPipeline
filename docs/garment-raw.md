# 参考图与文字生成服装原模

从桌面工作台加载 `surface → garmentRawNative`，也可以打开 [原模示例工程](../examples/garmentRawNative.ozoo)。每次制作一件服装。输入可以是一段款式描述、一张参考图，或同件服装的正、背和侧面照片。使用单件服装完整可见的图片可提供较完整的轮廓证据。只有描述时，OpenAI 图像节点先生成一张参考图。

## 运行环境

在能运行 GarmentCode 的 Python 环境中安装其依赖。将 `GARMENTCODE_ROOT` 指向有 `assets/design_params/t-shirt.yaml` 的检出目录，将 `GARMENTCODE_PYTHON` 指向该环境的解释器。工作台默认查找 `~/.local/share/ozoopipe/garmentcode` 下的工程及其 `.venv`。在「产线 → API 连接设置」配置规划、图像及 Tripo 所用的 API，并切换到「API 实时」。

## 原模与交付

产线根据原图和坐标尺，记录衣型、外部轮廓和可见细节，再用 GarmentCode 生成二维纸样和配对缝线。Tripo 按整件服装生成三维曲面，原生网格保留 UV 及材质槽。最后一组节点对照参考轮廓，并根据网格检查决定是否调整袖姿、裤腿或吊坠间距。

在任务输出中查看「细节模型 · 原生 UV 与空材质」和末端「验收后 · 袖姿及裤腿、吊坠间隙」节点。网格文件在对应节点的 `garment/` 子目录中。末端发生姿态调整时会生成 `garment_apose.glb`。通过节点的 `model.path` 查找实际采用的网格，保留同目录的纸样、原始建模结果和报告文件。

把该 GLB 文件路径作为 `cloth --source`，或先用 `NormalizeResource` 转为标准 `3d_raw`，即可继续加工 Sim、Visual Low、Visual High 和最终的分层 USD。
