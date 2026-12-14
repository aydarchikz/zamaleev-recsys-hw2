# Данные и запуск

Замалеев Айдар Айнурович

[Архив Дзена](https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=0) (763 МБ).
При первом запуске ноутбук скачивает архив и распаковывает два файла в `hw2/data/zen_dataset/`.

- `user_ratings.gz` содержит словари оценок `trainRatings` и `testRatings`.
- `item_meta.gz` содержит заголовки и тексты статей.

Если скачивание не сработало, положите архив в `hw2/data/zen_dataset.tar.gz` и повторите запуск.

Из корня проекта выполните команды для Python 3.13.

```bash
cd hw2
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Откройте [experiments.ipynb](experiments.ipynb) в VS Code или Jupyter, выберите ядро из `.venv` и выполните ячейки по порядку.

Используются все 75 910 пользователей. Внутри каждого пользователя делим `trainRatings` на историю, обучение и валидацию (60/20/20, `seed=42`). В каталог входят статьи с непустым заголовком и текстом, которые получили в истории не менее 30 оценок, в том числе хотя бы три положительные. Исходные `testRatings` нужны только для итоговой оценки.
