# Инференс Qwen2.5-0.5B-Instruct GGUF

Замер задержки и пропускной способности llama-server на CPU. Температура 0, фиксированные промпты, каждая точка — три повтора.

```powershell
python bench.py
```

Нужны `tools/llama/llama-server.exe` (llama.cpp b12977, CPU x64) и файлы в `models/`:

- `qwen2.5-0.5b-instruct-q4_k_m.gguf`
- `qwen2.5-0.5b-instruct-q8_0.gguf`

Результаты: `results/table.csv` (среднее и медиана), `results/raw.jsonl` (сырые замеры), `results/hardware.json` (условия). Разбор: `report.md`.
