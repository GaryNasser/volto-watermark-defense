"""Volto 语音数据保护实现。

两阶段方法：
  Stage 1  说话人相关信号移除（纵向二分裁剪 + 横向 ACO 裁剪）
  Stage 2  说话人无关信号添加（Volto+ 时域水印 / Volto* 频域 GAN 水印）
"""

__version__ = "0.1.0"
