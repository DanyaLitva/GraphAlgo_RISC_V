# GraphAlgo RISC-V

Библиотека графовых алгоритмов на основе маскированного умножения разреженных матриц в формате CSR. Реализованы MCA, MSA и Heap. Для параллельной обработки строк используется OpenMP. Векторные ядра используют расширение RISC-V Vector 1.0.

## Реализации маскированного умножения

| Алгоритм | Скалярная реализация | Векторная реализация RVV |
|---|---|---|
| MCA | [Scalar](include/matrix_la.h#L169) | [RVV](include/matrix_la.h#L200) |
| MSA | [Scalar](include/matrix_la.h#L361) | [int](include/matrix_la.h#L566), [float](include/matrix_la.h#L483), [double](include/matrix_la.h#L400) |
| Heap | [Scalar](include/matrix_la.h#L668) | [RVV](include/matrix_la.h#L742) |

## Сборка и проверка корректности

Нужны компилятор C++17, CMake 3.20+ и OpenMP.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

`make test` выполняет сборку и CTest. Тесты проверяют маскированное произведение, подсчёт треугольников и случай 4-truss, в котором удаление рёбер требует нескольких проходов. Тестовые данные для CTest входят в репозиторий.

Для сборки на RISC-V с RVV 1.0 используйте отдельный каталог.

```sh
cmake -S . -B build-rvv -DCMAKE_BUILD_TYPE=Release -DWITH_RVV=ON -DMCA_LMUL=1 -DHEAP_LMUL=1
cmake --build build-rvv --parallel
ctest --test-dir build-rvv --output-on-failure
```

Параметры `MCA_LMUL` и `HEAP_LMUL` принимают 1, 2 или 4. Доступны ярлыки `make rvv-native`, `make test_rvv` и `make rvv` для кросс-сборки с настройками из `toolchains/`. В VS Code проект можно открыть в Dev Container. Он предоставляет Linux-среду для скалярной сборки.

## Сравнение MCA и MSA

```sh
./build/graph_benchmark mxm graphs/cage3.mtx 1 11
./build/graph_benchmark mxm graphs/netherlands_osm.mtx 8 11 > mxm.csv
./build/graph_benchmark triangles graphs/netherlands_osm.mtx 8 11
./build/graph_benchmark k-truss graphs/netherlands_osm.mtx 8 11 3
```

Аргументы после имени файла задают число потоков, число замеров и, только для k-truss, значение `k`. По умолчанию используются 1 поток, 11 замеров и `k=3`. Принимаются `.mtx` и `.bin`, созданные штатным `convert_to_bin`. Числовые значения входа заменяются единицами. Для треугольников и k-truss проверяется симметричность структуры и отсутствие петель. Во всех задачах столбцы внутри строк CSR должны быть отсортированы и уникальны.

Перед замерами выполняется прогрев и сверка результатов всех вариантов. Порядок их запуска сдвигается между замерами. Выходной CSV содержит фактическое число потоков, размер матрицы, число хранимых записей, медиану и минимум в микросекундах. Малые MxM измеряются сериями вызовов с пересчётом на один вызов. MxM использует заранее выделенный выход, а треугольники и k-truss используют интервалы штатных функций, которые исключают подготовку входа. Сборка без RVV выводит только скалярные строки.

`make benchmark` запускает тот же инструмент. Параметры задаются как `GRAPH=...`, `WORKLOAD=...`, `THREADS=...`, `SAMPLES=...` и `k=...`. Отладочные программы `mxm_test`, `triangle_test` и `k_truss_test` всё ещё доступны для существующих сценариев.

## Набор графов

| Файл | Структура | Для чего использовать |
|---|---|---|
| `graphs/cage3.mtx` | Малый граф из модели электрофореза ДНК | Быстрая проверка MxM |
| `graphs/netherlands_osm.mtx` | Разреженный неориентированный дорожный граф | MxM, треугольники, k-truss |
| `triangular_grid.mtx` | Триангулированная сетка с близкими степенями вершин | Нагрузка с регулярными связями |
| `degree_skewed.mtx` | Синтетический граф с неравномерными степенями | Нагрузка с узлами высокой степени |

Два синтетических графа строятся без загрузки данных. По умолчанию у обоих по 65 536 вершин.

```sh
python3 tools/generate_benchmark_graphs.py graphs/generated
./build/graph_benchmark mxm graphs/generated/triangular_grid.mtx 8
./build/graph_benchmark mxm graphs/generated/degree_skewed.mtx 8
```

[Дополнительные матрицы для сценариев Makefile](https://drive.google.com/file/d/1IGwGVefNt90q9l977yTW3p0unQdssD_o/view?usp=sharing)
