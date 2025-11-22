# -*- coding: utf-8 -*-
"""
Create Date Time : 2025/11/14 21:35
Create User : sunny
Desc : runner
"""
import sys

print(sys.path)
# 下列from...import...能够正常运行的前提条件是，classify_17flowers所在的父文件夹路径在sys.path环境变量中
from img_classify.impls.flowers_trainer import FlowersTrainer

if __name__ == '__main__':
    trainer = FlowersTrainer(
        train_path=r"datas/train",
        val_path=r"datas/val",
        batch_size=8,
        total_epoch=30,
        root_dir="./output",
        img_target_size=(100, 100),
        # early_stoppomg_patience=5,
    )
    trainer.train()
