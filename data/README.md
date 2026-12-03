# Входные данные

Исследовательский файл хранится локально по пути **data/hourly_energy.xlsx**. Параметр **--data-path** позволяет указать другой файл. Программа читает первый лист XLSX с заголовками в первой строке и сопоставляет первые четыре столбца по порядку.

| Столбец | Содержание |
| --- | --- |
| 1 | Начало часового интервала |
| 2 | Конец часового интервала |
| 3 | Электропотребление за час, МВт·ч |
| 4 | Температура воздуха, °C |

Для воспроизведения исследования используется ряд с 01.01.2012 по 31.01.2023. Границы выборок задаются в [конфигурации](../energy_forecasting/config.py). Для проверки программы на искусственном ряде см. [быстрый запуск](../README.md#быстрый-запуск).

The research workbook is kept locally as **data/hourly_energy.xlsx**. Use **--data-path** to select another XLSX file. The loader reads the first sheet with a header row and interprets the first four columns as interval start, interval end, hourly consumption (MWh), and air temperature (°C). See the [quick start](../README.EN.md#quick-start) to generate a synthetic input.
