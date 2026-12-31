@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ============================================
echo  1/3 数据集体检
echo ============================================
uv run python -m src.validate_data --data-root dataset

echo.
echo ============================================
echo  2/3 训练（ResNet18 迁移学习）
echo ============================================
uv run python -m src.train --data-root dataset --model resnet18 --epochs 15

echo.
echo ============================================
echo  3/3 测试集评估
echo ============================================
uv run python -m src.evaluate --ckpt models/best_resnet18.pth

echo.
echo 全部完成：模型在 models\，图表在 reports\，日志在 logs\
pause
