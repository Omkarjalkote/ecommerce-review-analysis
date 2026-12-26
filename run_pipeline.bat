@echo off
title E-Commerce Review Analysis NLP Pipeline
echo ==============================================================
echo    Starting E-Commerce Review Tagging and Analysis Pipeline
echo ==============================================================
echo.
if exist ".venv\Scripts\activate.bat" call ".venv\Scripts\activate.bat"
python ecommerce_review_nlp_pipeline.py
echo.
echo ==============================================================
echo    Running 100-Sample Benchmark Model Evaluation
echo ==============================================================
python evaluate_model.py
echo.
pause
