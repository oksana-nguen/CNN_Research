# CNN Research

Python-проект на основе исходного блокнота (178 ячеек). Код обучения и вычисления метрик сохранён, экспериментальные блоки обёрнуты в функции.

## Запуск

Откройте папку в PyCharm, создайте виртуальное окружение и установите зависимости:

```bash
pip install -r requirements.txt
```

Для GPU используйте подходящую сборку PyTorch. Запуск всех экспериментов с обучением базовых моделей:

```bash
python main.py
```

Для использования уже обученных базовых моделей положите `smallcnn_baseline_weights.pth`, `resnet18_baseline_weights.pth`, `vgg11_baseline_weights.pth` в `weights/`:

```bash
python main.py --reuse-baseline
```

Отдельные эксперименты: `python main.py --experiment attacks --reuse-baseline`, `python main.py --experiment focal`, `python main.py --experiment calibration`. Допустимые значения: all, baseline, attacks, defenses, smoothing, calibration, focal, uncertainty, ood. Smoothing, calibration, uncertainty и ood используют сохранённые базовые веса; uncertainty повторно проводит калибровку, ood дополнительно выполняет uncertainty. Focal обучает свою модель. Защиты и обучение с шумом обучаются даже при --reuse-baseline. Графики сохраняются и показываются как в блокноте.

